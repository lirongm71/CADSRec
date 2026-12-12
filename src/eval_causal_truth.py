# -*- coding: utf-8 -*-
"""Causal truth evaluation (Amazon-Electronics-SemiSyn, Table 7).

Independent of the training code: it only loads a trained CSRec / CADSRec
checkpoint, runs a counterfactual forward pass for every event in the test set
to estimate the individual treatment effect (ITE), and compares it against the
true potential outcomes (p_y0 / p_y1 / ite = p_y1 - p_y0) exposed by
events.csv.gz.

Convention (matches the data generator's treatment/response variables exactly):
  Treatment: the previous-step decision D_{t-1};
  Outcome:   the current-step decision D_t;
  Held fixed: user, observed history, and the current recommended item S_t.
  For each event, only the last historical decision is set to 0 / 1 and two
  intervention forward passes are run:
      p_y0_hat = sigma(h(D_{t-1}=0)^T e_{S_t})
      p_y1_hat = sigma(h(D_{t-1}=1)^T e_{S_t})
      tau_hat  = p_y1_hat - p_y0_hat

Metrics:
  ITE-MAE  = mean(|tau_hat - tau|)
  PEHE     = sqrt(mean((tau_hat - tau)^2))
  ATE Error= |mean(tau_hat) - mean(tau)|
  ITE Spearman = Spearman rank correlation (measures ranking of causal effect strength)

Does not use obs_emb(), the full-item softmax, or the CR/NCR from Treatment.py.
"""

from __future__ import annotations

import csv
import gzip
import os

import numpy as np
import torch
from scipy.stats import spearmanr

from model import MODEL_DICT
from model.csrec import CSRecModel
from model.cadsrec import CADSRecModel
from utils import parse_args, set_seed, set_logger, check_path
from amazon_semisyn_dataset import load_event_data, MIN_HISTORY


def _left_pad(values, length):
    values = list(values)[-length:]
    return [0] * (length - len(values)) + values


def main():
    args = parse_args()
    set_seed(args.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    device = torch.device("cuda" if torch.cuda.is_available() and not args.no_cuda else "cpu")

    log_name = args.load_model or args.train_name
    check_path(args.output_dir)
    logger = set_logger(os.path.join(
        args.output_dir, f"eval_causal_truth_{log_name}_seed{args.seed}.log"))

    model_tag = "CADSRec" if args.use_cadsrec else "CSRec"
    logger.info("========== Causal truth evaluation (Amazon-Electronics-SemiSyn) ==========")
    logger.info("Model: %s (Backbone: %s) | Seed: %d", model_tag, args.model_type, args.seed)

    # 1. Load event-level data (items/decisions/split_codes align row-by-row with events.csv.gz)
    meta, max_item, obs, items, decisions, split_codes, events_per_user = load_event_data(args)
    num_users = int(meta["num_users"])
    args.item_size = max_item + 1
    args.num_users = num_users + 1
    logger.info("Data: users=%d, items=%d, intervention events per user=%d",
                num_users, max_item, events_per_user)

    # 2. Read true potential outcomes (aligned by CSV row order = global_idx)
    event_path = os.path.join(args.semisyn_dir, meta["files"]["events"])
    true_p_y0 = np.empty(len(items), dtype=np.float64)
    true_p_y1 = np.empty(len(items), dtype=np.float64)
    true_ite = np.empty(len(items), dtype=np.float64)
    with gzip.open(event_path, "rt", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for idx, row in enumerate(reader):
            true_p_y0[idx] = float(row["p_y0"])
            true_p_y1[idx] = float(row["p_y1"])
            true_ite[idx] = float(row["ite"])
    assert np.allclose(true_ite, true_p_y1 - true_p_y0, atol=1e-9), "ite != p_y1 - p_y0"
    logger.info("True ITE check passed: ite = p_y1 - p_y0 (consistent per event)")

    # 3. Test target set (identical selection to get_dataloder)
    all_indices = np.arange(len(split_codes), dtype=np.int64)
    event_positions = all_indices % events_per_user
    eligible = event_positions >= MIN_HISTORY
    test_idx = all_indices[(split_codes == 2) & eligible]
    per_user = np.bincount(test_idx // events_per_user)
    logger.info("test events = %d | events per user: unique=%s, min=%d, max=%d",
                len(test_idx), np.unique(per_user).tolist(), per_user.min(), per_user.max())

    # 4. Load pretrained + stage-2 model
    pretrained = MODEL_DICT[args.model_type.lower()](args=args)
    args.pretrain_path = os.path.join(args.output_dir, args.load_pretrain_model + ".pt")
    original_state_dict = pretrained.state_dict()
    new_dict_pretrain = torch.load(args.pretrain_path, map_location=device)
    for key in new_dict_pretrain:
        original_state_dict[key] = new_dict_pretrain[key]
    pretrained.load_state_dict(original_state_dict)

    if args.use_cadsrec:
        model = CADSRecModel(args=args, pretrain_model=pretrained)
    else:
        model = CSRecModel(args=args, pretrain_model=pretrained)

    args.checkpoint_path = os.path.join(args.output_dir, args.load_model + ".pt")
    ckpt = torch.load(args.checkpoint_path, map_location=device)
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(ckpt.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    non_pretrain_missing = [k for k in missing if not k.startswith("pretrain_model.")]
    if non_pretrain_missing:
        raise RuntimeError(
            "checkpoint is missing main-model parameters (random init would pollute results): %s" % non_pretrain_missing[:10])
    if missing:
        logger.warning("checkpoint is missing pretrain parameters (covered by the separately loaded pretrained model): %d", len(missing))
    if unexpected:
        logger.warning("checkpoint has extra parameters (ignored): %d", len(unexpected))
    sd = model.state_dict()
    for key in ckpt:
        if key in sd:
            sd[key] = ckpt[key]
    model.load_state_dict(sd)
    model = model.to(device)
    model.eval()

    # 5. Counterfactual forward: fix user/history/target item, change only the last historical decision
    max_len = args.max_seq_length
    tau_hat_parts, p0_parts, p1_parts = [], [], []
    with torch.no_grad():
        for start in range(0, len(test_idx), args.batch_size):
            batch_g = test_idx[start:start + args.batch_size]
            user_ids = []
            rec_ids_list, dec_input_list, user_seq_list, targets = [], [], [], []
            for g in batch_g:
                g = int(g)
                uid = g // events_per_user
                us = uid * events_per_user
                rec_ids_list.append(_left_pad(items[us:g + 1], max_len))
                dec_input_list.append(_left_pad(decisions[us:g], max_len))
                user_seq_list.append(_left_pad(obs[uid][:-1], max_len))
                user_ids.append(uid)
                targets.append(int(items[g]))

            user_seq_t = torch.tensor(user_seq_list, dtype=torch.long, device=device)
            rec_ids_t = torch.tensor(rec_ids_list, dtype=torch.long, device=device)
            dec_input_t = torch.tensor(dec_input_list, dtype=torch.long, device=device)
            user_ids_t = torch.tensor(user_ids, dtype=torch.long, device=device)
            targets_t = torch.tensor(targets, dtype=torch.long, device=device)

            # Target item = last position of rec_ids (S_t), consistent with the CSV item_id
            assert torch.equal(targets_t, rec_ids_t[:, -1]), "target item inconsistent with last position of rec_ids"

            # Shift the recommendation sequence right by one: the model input only goes up to
            # S_{t-1} (consistent with f_t in training's calculate_loss, so the current target
            # item S_t is not leaked into the input); the target S_t is only used to index the
            # predicted-probability column.
            rec_history_t = rec_ids_t.clone()
            rec_history_t[:, 1:] = rec_ids_t[:, :-1]
            rec_history_t[:, :1] = 0

            item_emb = model.item_embeddings.weight
            row = torch.arange(targets_t.size(0), device=device)

            def prob_given_last_decision(dec_val):
                di = dec_input_t.clone()
                di[:, -1] = dec_val
                h = model(user_seq=user_seq_t, rec_ids=rec_history_t,
                          decision_input=di, user_ids=user_ids_t)
                h = h[:, -1, :]
                probs = torch.sigmoid(torch.matmul(h, item_emb.transpose(0, 1)))
                return probs[row, targets_t]

            p0 = prob_given_last_decision(0)   # p_y0_hat
            p1 = prob_given_last_decision(1)   # p_y1_hat
            tau = p1 - p0

            tau_hat_parts.append(tau.cpu().numpy())
            p0_parts.append(p0.cpu().numpy())
            p1_parts.append(p1.cpu().numpy())

    tau_hat = np.concatenate(tau_hat_parts)
    p0_hat = np.concatenate(p0_parts)
    p1_hat = np.concatenate(p1_parts)
    tau_true = true_ite[test_idx]

    # 6. Metrics
    ite_mae = float(np.mean(np.abs(tau_hat - tau_true)))
    pehe = float(np.sqrt(np.mean((tau_hat - tau_true) ** 2)))
    ate_error = float(np.abs(np.mean(tau_hat) - np.mean(tau_true)))
    _spearman_res = spearmanr(tau_hat, tau_true)
    spearman = float(_spearman_res.correlation) if hasattr(_spearman_res, "correlation") else float(_spearman_res[0])

    # Diagnostics
    true_ate = float(np.mean(tau_true))
    pred_ate = float(np.mean(tau_hat))
    p0_mean = float(np.mean(p0_hat))
    p1_mean = float(np.mean(p1_hat))
    neg_ite_ratio = float(np.mean(tau_hat < 0))

    logger.info("---------- Main metrics (Table 7) ----------")
    logger.info("ITE-MAE:      %.6f", ite_mae)
    logger.info("PEHE:         %.6f", pehe)
    logger.info("ATE Error:    %.6f", ate_error)
    logger.info("ITE Spearman: %.6f", spearman)
    logger.info("---------- Diagnostics ----------")
    logger.info("True ATE:        %.6f", true_ate)
    logger.info("Predicted ATE:   %.6f", pred_ate)
    logger.info("p_y0_hat mean:   %.6f", p0_mean)
    logger.info("p_y1_hat mean:   %.6f", p1_mean)
    logger.info("predicted negative-ITE ratio: %.6f", neg_ite_ratio)
    logger.info("================================================")

    print("=" * 60)
    print(f"[{model_tag} seed={args.seed}] Table 7 metrics")
    print(f"  ITE-MAE      = {ite_mae:.6f}")
    print(f"  PEHE         = {pehe:.6f}")
    print(f"  ATE Error    = {ate_error:.6f}")
    print(f"  ITE Spearman = {spearman:.6f}")
    print(f"  [diagnostics] true ATE={true_ate:.6f} predicted ATE={pred_ate:.6f} "
          f"p_y0_mean={p0_mean:.6f} p_y1_mean={p1_mean:.6f} negative-ITE ratio={neg_ite_ratio:.6f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
