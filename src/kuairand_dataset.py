# -*- coding: utf-8 -*-
"""
KuaiRand-Pure stage-2 event-level data loader (CSRec / CADSRec).

Replaces interv_dataset for the KuaiRand-Pure real random-intervention main task. Reads the
preprocessed artifacts random_events.csv / standard_clicks.csv / obs_frozen.txt / meta.json
and builds event-level samples under a strict temporal split.

Design (consistent with the agreed plan):
  1. Strict temporal split: train/valid/test is decided by event date (the split column of
     random_events.csv).
  2. Cross-split history inheritance: the rec/dec history and the obs context contain all
     events strictly before the target event timestamp, so they are not truncated at split
     boundaries (history is inherited across train/valid/test).
  3. Full-timeline sessions: session_id is computed over each user's full timeline, so
     sessions are not truncated at split boundaries.
  4. Minimum history: an event is a prediction target only if at least MIN_HISTORY random
     exposures precede it (keeps the causal-chain prefix real).
  5. Deterministic evaluation: valid/test are iterated in order, without bootstrap
     sampling with replacement.
  6. Configurable training sampling: user-balanced (default, each user contributes the
     median number of samples per epoch) or plain uniform event sampling.

Batch format matches Trainer_csrec (see trainers.py):
  train      : (user_id, rec_ids, dec_input, user_seq, answers, same_target)          # 6-tuple
  valid/test : (user_id, rec_ids, rec_quest, dec_input, user_seq, answers, last_seq)  # 7-tuple
where:
  rec_ids   recommendation sequence (includes the target item, last position S_t)
  dec_input decision sequence (excludes the target decision D_t; after left-padding it is
            shifted right by one relative to rec_ids, i.e. dec_input[p] is the decision
            D_{t-1} of the item before rec_ids[p], consistent with the CSRec causal structure)
  user_seq  observation context (frozen = fixed early clicks; rolling = clicks before the
            target time), with leave-one-out: all but the last item are the context and the
            last item is last_seq for HR@10 evaluation
  answers   target decision D_t in {0,1}
  rec_quest target recommended item S_t (for evaluation)
  last_seq  held-out observation-context item (for HR@10)
"""

import os
import csv
import json
import random
from collections import defaultdict

import torch
from torch.utils.data import Dataset, DataLoader, SequentialSampler, Sampler, RandomSampler

# ---------------------------------------------------------------------------
# Tunable rules (consistent with the preprocessed artifacts)
# ---------------------------------------------------------------------------
MIN_HISTORY = 2             # min historical random exposures required before a target event (keeps rec_ids[:, -2/-3] real)


class KuaiRandEventDataset(Dataset):
    """Event-level sample dataset. samples is a list[dict], each dict contains:
    user_id, rec_ids(list), dec_input(list), user_seq(list), answer(int),
    rec_quest(int), last_seq(int)
    """
    def __init__(self, args, samples, data_type):
        self.args = args
        self.max_len = args.max_seq_length
        self.samples = samples
        self.data_type = data_type

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        s = self.samples[index]
        user_id = s["user_id"]
        rec_items = s["rec_ids"]
        dec_input = s["dec_input"]
        user_seq = s["user_seq"]
        answer = s["answer"]

        rec_items = [0] * (self.max_len - len(rec_items)) + rec_items
        rec_items = rec_items[-self.max_len:]
        dec_input = [0] * (self.max_len - len(dec_input)) + dec_input
        dec_input = dec_input[-self.max_len:]
        user_seq = [0] * (self.max_len - len(user_seq)) + user_seq
        user_seq = user_seq[-self.max_len:]

        assert len(rec_items) == self.max_len
        assert len(dec_input) == self.max_len
        assert len(user_seq) == self.max_len

        if self.data_type == "train":
            return (
                torch.tensor(user_id, dtype=torch.long),
                torch.tensor(rec_items, dtype=torch.long),
                torch.tensor(dec_input, dtype=torch.long),
                torch.tensor(user_seq, dtype=torch.long),
                torch.tensor([answer], dtype=torch.long),
                torch.zeros(0, dtype=torch.long),  # same_target (unused)
            )
        else:
            return (
                torch.tensor(user_id, dtype=torch.long),
                torch.tensor(rec_items, dtype=torch.long),
                torch.tensor([s["rec_quest"]], dtype=torch.long),  # [1]
                torch.tensor(dec_input, dtype=torch.long),
                torch.tensor(user_seq, dtype=torch.long),
                torch.tensor([answer], dtype=torch.long),
                torch.tensor(s["last_seq"], dtype=torch.long),
            )


class UserBalancedSampler(Sampler):
    """User-balanced training sampler: each epoch each user contributes samples_per_user
    samples (defaults to the median per-user sample count), avoiding domination by
    highly-active users under uniform sample sampling.

    Uses an independent random.Random(seed), decoupled from the global RNG for
    reproducibility.
    """
    def __init__(self, user_of_sample, samples_per_user=None, seed=0):
        self.groups = defaultdict(list)
        for idx, uid in enumerate(user_of_sample):
            self.groups[uid].append(idx)
        self.users = list(self.groups.keys())
        sizes = sorted(len(v) for v in self.groups.values())
        self.samples_per_user = samples_per_user or sizes[len(sizes) // 2]
        self.length = len(self.users) * self.samples_per_user
        self.rng = random.Random(seed)

    def __iter__(self):
        users = self.users[:]
        self.rng.shuffle(users)
        indices = []
        for u in users:
            idxs = self.groups[u]
            if len(idxs) >= self.samples_per_user:
                chosen = self.rng.sample(idxs, self.samples_per_user)
            else:
                chosen = [self.rng.choice(idxs) for _ in range(self.samples_per_user)]
            indices.extend(chosen)
        self.rng.shuffle(indices)
        return iter(indices)

    def __len__(self):
        return self.length


def _read_meta(meta_path):
    with open(meta_path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_event_data(args):
    """Read event-level artifacts; returns (meta, num_users, max_item, random_events, std_clicks, obs_frozen).

    random_events : user -> list[(timestamp, item_id, is_click, split, session_id)] (time-ordered)
    std_clicks    : user -> list[(timestamp, item_id)] (time-ordered)
    obs_frozen    : user -> list[item_id] (fixed early click sequence)
    """
    meta = _read_meta(os.path.join(args.kuairand_dir, "meta.json"))
    num_users = int(meta["num_users"])
    max_item = int(meta["vocab_size"])

    random_events = defaultdict(list)
    rnd_path = os.path.join(args.kuairand_dir, "random_events.csv")
    with open(rnd_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = int(row["user_id"])
            random_events[u].append((
                int(row["timestamp"]),
                int(row["item_id"]),
                int(row["is_click"]),
                row["split"],
                int(row["session_id"]),
            ))
    for u in random_events:
        random_events[u].sort(key=lambda e: e[0])

    std_clicks = defaultdict(list)
    std_path = os.path.join(args.kuairand_dir, "standard_clicks.csv")
    with open(std_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            u = int(row["user_id"])
            std_clicks[u].append((int(row["timestamp"]), int(row["item_id"])))
    for u in std_clicks:
        std_clicks[u].sort(key=lambda e: e[0])

    obs_frozen = {}
    obs_path = os.path.join(args.kuairand_dir, "obs_frozen.txt")
    with open(obs_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            parts = line.split(",")
            u = int(parts[0])
            obs_frozen[u] = [int(x) for x in parts[1:]]

    return meta, num_users, max_item, random_events, std_clicks, obs_frozen


def build_seq_dic_lists(num_users, random_events, std_clicks, obs_frozen, obs_mode):
    """Build the per-user full sequences required by seq_dic (used by generation_matrix_flex to build mask matrices)."""
    user_seq = []
    rec_seq = []
    dec_seq = []
    for u in range(num_users):
        if obs_mode == "frozen":
            user_seq.append(list(obs_frozen.get(u, [])))
        else:
            user_seq.append([it for (_ts, it) in std_clicks.get(u, [])])
        evs = random_events.get(u, [])
        rec_seq.append([it for (_ts, it, _c, _s, _sid) in evs])
        dec_seq.append([c for (_ts, _it, c, _s, _sid) in evs])
    return user_seq, rec_seq, dec_seq


def build_samples(args, num_users, random_events, std_clicks, obs_frozen, split):
    """Build the event-level sample list (list[dict]) for a given split."""
    samples = []
    max_len = args.max_seq_length
    obs_mode = getattr(args, "obs_mode", "frozen")

    for u in range(num_users):
        events = random_events.get(u, [])
        if not events:
            continue
        frozen_seq = obs_frozen.get(u, [])
        std_u = std_clicks.get(u, [])

        rec_hist = []  # recommended items before the target (cross-split, includes skipped items, truncated to max_len)
        dec_hist = []  # decisions before the target (cross-split, truncated to max_len)

        for i, (ts, item, click, sp, sid) in enumerate(events):
            is_target = sp == split and i >= MIN_HISTORY

            if is_target:
                # ---- observation context (leave-one-out: last item held out as last_seq) ----
                if obs_mode == "frozen":
                    obs_items = frozen_seq
                else:  # rolling: clicks before the target time
                    obs_items = [it for (_ts2, it) in std_u if _ts2 < ts]

                if len(obs_items) >= 1:
                    last_seq = obs_items[-1]
                    user_seq = obs_items[:-1]
                else:
                    last_seq = 0
                    user_seq = []

                samples.append({
                    "user_id": u,
                    "rec_ids": (rec_hist + [item])[-max_len:],
                    "dec_input": list(dec_hist),
                    "user_seq": user_seq[-max_len:],
                    "answer": click,
                    "rec_quest": item,
                    "last_seq": last_seq,
                })

            # whether or not it is a target, the current event enters the history (cross-split inheritance)
            rec_hist.append(item)
            dec_hist.append(click)
            if len(rec_hist) > max_len:
                rec_hist = rec_hist[-max_len:]
                dec_hist = dec_hist[-max_len:]

    return samples


def get_seq_dic(args):
    """Load event-level data; returns (seq_dic, max_item, num_users)."""
    meta, num_users, max_item, random_events, std_clicks, obs_frozen = load_event_data(args)
    obs_mode = getattr(args, "obs_mode", "frozen")
    user_seq, rec_seq, dec_seq = build_seq_dic_lists(
        num_users, random_events, std_clicks, obs_frozen, obs_mode
    )
    seq_dic = {
        "user_seq": user_seq,
        "rec_seq": rec_seq,
        "dec_seq": dec_seq,
        "num_users": num_users,
        # reused by get_dataloder to avoid re-reading from disk
        "_random_events": random_events,
        "_std_clicks": std_clicks,
        "_obs_frozen": obs_frozen,
        "_obs_mode": obs_mode,
    }
    return seq_dic, max_item, num_users


def get_dataloder(args, seq_dic):
    """Build train/eval/test DataLoaders (train uses user-balanced sampling, eval/test iterate deterministically in order)."""
    random_events = seq_dic["_random_events"]
    std_clicks = seq_dic["_std_clicks"]
    obs_frozen = seq_dic["_obs_frozen"]
    num_users = seq_dic["num_users"]

    train_samples = build_samples(args, num_users, random_events, std_clicks, obs_frozen, "train")
    valid_samples = build_samples(args, num_users, random_events, std_clicks, obs_frozen, "valid")
    test_samples = build_samples(args, num_users, random_events, std_clicks, obs_frozen, "test")

    nw = args.num_workers

    train_dataset = KuaiRandEventDataset(args, train_samples, "train")
    if getattr(args, "train_sampling", "balanced") == "balanced":
        train_sampler = UserBalancedSampler([s["user_id"] for s in train_samples], seed=args.seed)
    else:
        train_sampler = RandomSampler(train_dataset)
    train_dataloader = DataLoader(train_dataset, sampler=train_sampler, batch_size=args.batch_size, num_workers=nw)

    eval_dataset = KuaiRandEventDataset(args, valid_samples, "valid")
    eval_sampler = SequentialSampler(eval_dataset)
    eval_dataloader = DataLoader(eval_dataset, sampler=eval_sampler, batch_size=args.batch_size, num_workers=nw)

    test_dataset = KuaiRandEventDataset(args, test_samples, "test")
    test_sampler = SequentialSampler(test_dataset)
    test_dataloader = DataLoader(test_dataset, sampler=test_sampler, batch_size=args.batch_size, num_workers=nw)

    print(f"[kuairand_dataset] train={len(train_samples)} valid={len(valid_samples)} "
          f"test={len(test_samples)} (users={num_users}, max_item=vocab)")
    return train_dataloader, eval_dataloader, test_dataloader
