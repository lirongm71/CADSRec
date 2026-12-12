import os
import time
import torch
import numpy as np

from model import MODEL_DICT
from trainers import Trainer_csrec, Trainer_rec
from utils import EarlyStopping, check_path, set_seed, parse_args, set_logger
from interv_dataset import get_seq_dic, get_dataloder, generation_matrix_flex
import obs_dataset
from model.csrec import CSRecModel
from model.cadsrec import CADSRecModel
from sklearn.metrics import roc_auc_score, average_precision_score
from eval_metrics import compute_intervention_metrics


def sigmoid(x):
  return 1 / (1 + np.exp(-x))


def interv_metric(pred_list_interv, answer_list_interv, logger, ratio = 0.2):
    # Original GPT4-books (interv) protocol: early stopping on AHR@0.2 (accuracy at threshold 0.8).
    count1 = 0.9
    count2 = 0.8
    count3 = 0.5
    pred_list_interv_convert_1 = np.piecewise(pred_list_interv, [pred_list_interv < count1, pred_list_interv >= count1], [0, 1])
    pred_list_interv_convert_2 = np.piecewise(pred_list_interv, [pred_list_interv < count2, pred_list_interv >= count2], [0, 1])
    pred_list_interv_convert_3 = np.piecewise(pred_list_interv, [pred_list_interv < count3, pred_list_interv >= count3], [0, 1])

    equal1 = np.argwhere(np.equal(pred_list_interv_convert_1, answer_list_interv) == True)
    equal2 = np.argwhere(np.equal(pred_list_interv_convert_2, answer_list_interv) == True)
    equal3 = np.argwhere(np.equal(pred_list_interv_convert_3, answer_list_interv) == True)

    interv_err = torch.nn.BCELoss()(torch.from_numpy(pred_list_interv).to(torch.float32), torch.from_numpy(answer_list_interv).to(torch.float32))

    logger.info('interventional error, BCE loss: {}, accuracy percentage @ 0.1: {}, @ 0.2: {}, @ 0.5: {}, AUC: {}'.format(
        interv_err,
        len(equal1) / (len(pred_list_interv) * len(pred_list_interv[0])),
        len(equal2) / (len(pred_list_interv) * len(pred_list_interv[0])),
        len(equal3) / (len(pred_list_interv) * len(pred_list_interv[0])),
        roc_auc_score(answer_list_interv, pred_list_interv)))

    return [len(equal2) / (len(pred_list_interv) * len(pred_list_interv[0]))]


def interv_metric_event(pred_list_interv, answer_list_interv, logger, ratio = 0.2):
    # KuaiRand-Pure event-level protocol: AUC/PR-AUC/Brier/ECE, early stopping on AUC (flattened 1D).
    prob = np.asarray(pred_list_interv, dtype=np.float64).ravel()
    label = np.asarray(answer_list_interv, dtype=np.float64).ravel()

    m = compute_intervention_metrics(label, prob)
    bce, auc, pr_auc, brier, ece = m["bce"], m["auc"], m["ap"], m["brier"], m["ece"]

    acc1 = float(((prob >= 0.9).astype(int) == label).mean())
    acc2 = float(((prob >= 0.8).astype(int) == label).mean())
    acc3 = float(((prob >= 0.5).astype(int) == label).mean())

    logger.info(
        'interventional metrics: BCE={:.4f} AUC={:.4f} PR-AUC={:.4f} Brier={:.4f} ECE={:.4f} | '
        'acc@0.1={:.4f} acc@0.2={:.4f} acc@0.5={:.4f}'.format(
            bce, auc, pr_auc, brier, ece, acc1, acc2, acc3)
    )

    # Early-stopping metric: AUC (more stable than threshold accuracy for imbalanced clicks).
    return [auc]


def log_stage2_efficiency(epoch_times, epoch_peak_memory_gb, args, logger):
    """Log stage-2 pure training time and peak training GPU memory for CSRec/CADSRec."""
    if not epoch_times:
        logger.info("Stage-2 training-efficiency stats unavailable: no training epoch completed.")
        return

    # The first epoch usually includes CUDA kernel init and cache warm-up; exclude it for multi-epoch runs.
    measured_times = epoch_times[1:] if len(epoch_times) > 1 else epoch_times
    excluded_first = len(epoch_times) > 1
    model_name = "CADSRec" if args.use_cadsrec else "CSRec"

    logger.info("========== Stage-2 Training Efficiency ==========")
    logger.info("Model: %s (Backbone: %s)", model_name, args.model_type)
    logger.info("Epochs completed: %d", len(epoch_times))
    logger.info(
        "Epochs timed: %d%s",
        len(measured_times),
        " (first-epoch init overhead excluded)" if excluded_first else "",
    )
    logger.info(
        "Avg. time per epoch: %.4f +/- %.4f s",
        float(np.mean(measured_times)),
        float(np.std(measured_times)),
    )

    if epoch_peak_memory_gb:
        logger.info(
            "Peak stage-2 training memory: %.4f GB",
            max(epoch_peak_memory_gb),
        )
        logger.info(
            "Memory metric: torch.cuda.max_memory_allocated(), trainer.train() only",
        )
    else:
        logger.info("Peak stage-2 training memory: unavailable (running on CPU)")
    logger.info("==================================================")

def main():

    args = parse_args()
    check_path(args.output_dir)
    log_path = os.path.join(args.output_dir, args.train_name + '.log')
    logger = set_logger(log_path)

    set_seed(args.seed)

    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    args.cuda_condition = torch.cuda.is_available() and not args.no_cuda
    device = torch.device("cuda" if args.cuda_condition else "cpu")

    ## load data
    dataset_format = getattr(args, 'dataset_format', 'interv')
    use_event = dataset_format in ('kuairand_event', 'amazon_semisyn_event')
    if dataset_format == 'kuairand_event':
        import kuairand_dataset
        seq_dic, max_item, num_users = kuairand_dataset.get_seq_dic(args)
        args.item_size = max_item + 1
        args.num_users = num_users + 1
        train_dataloader, eval_dataloader, test_dataloader = kuairand_dataset.get_dataloder(args, seq_dic)
    elif dataset_format == 'amazon_semisyn_event':
        import amazon_semisyn_dataset
        seq_dic, max_item, num_users = amazon_semisyn_dataset.get_seq_dic(args)
        args.item_size = max_item + 1
        args.num_users = num_users + 1
        train_dataloader, eval_dataloader, test_dataloader = amazon_semisyn_dataset.get_dataloder(args, seq_dic)
    else:
        seq_dic, max_item, num_users = get_seq_dic(args)
        args.item_size = max_item + 1
        args.num_users = num_users + 1
        train_dataloader, eval_dataloader, test_dataloader = get_dataloder(args, seq_dic)

    args.checkpoint_path = os.path.join(args.output_dir, args.train_name + '.pt')
    args.same_target_path = os.path.join(args.data_dir, args.obs_data_name+'_same_target.npy')

    logger.info(str(args))
    # define pre-trained model here, load pre-trained model parameters
    pretrained = MODEL_DICT[args.model_type.lower()](args=args)
    args.pretrain_path = os.path.join(args.output_dir, args.load_pretrain_model + '.pt')

    original_state_dict = pretrained.state_dict()
    new_dict_pretrain = torch.load(args.pretrain_path, map_location=device)
    logger.info(new_dict_pretrain.keys())
    for key in new_dict_pretrain:
        original_state_dict[key] = new_dict_pretrain[key]
    pretrained.load_state_dict(original_state_dict)

    # defined our model
    if args.use_cadsrec:
        model = CADSRecModel(args=args, pretrain_model=pretrained)
        logger.info("Using CADSRec model")
    else:
        model = CSRecModel(args=args, pretrain_model=pretrained)
        logger.info("Using original CSRec model")
    logger.info(model)

    # Backbone freeze status (CADSRec freezes it internally; CSRec-Frozen is triggered by --freeze_backbone)
    backbone_total = sum(p.nelement() for p in model.pretrain_model.parameters())
    backbone_trainable = sum(p.nelement() for p in model.pretrain_model.parameters() if p.requires_grad)
    logger.info("freeze_backbone=%s | Trainable backbone parameters=%d/%d"
                % (getattr(args, "freeze_backbone", False), backbone_trainable, backbone_total))

    if args.TE_model:
        obs_seq_dic, obs_max_item, num_users = obs_dataset.get_seq_dic(args)
        obs_train_dataloader, obs_eval_dataloader, obs_test_dataloader = obs_dataset.get_dataloder(args, obs_seq_dic)
        trainer = Trainer_csrec(model, obs_train_dataloader, obs_eval_dataloader, obs_test_dataloader, args, logger)
    else:
        trainer = Trainer_csrec(model, train_dataloader, eval_dataloader, test_dataloader, args, logger)

    args.test_obs_matrix = generation_matrix_flex(seq_dic['user_seq'], seq_dic['num_users'], max_item+1, pred_step=1)
    args.test_interv_matrix = generation_matrix_flex(seq_dic['rec_seq'], seq_dic['num_users'], max_item+1, pred_step=1)

    # evaluate successfully trained model
    if args.do_eval:
        if args.load_model is None:
            logger.info(f"No model input!")
            exit(0)
        else:
            args.checkpoint_path = os.path.join(args.output_dir, args.load_model + '.pt')
            trainer.load(args.checkpoint_path)
            logger.info(f"Load model from {args.checkpoint_path} for test!")
            interv_test_score, test_score, pred_list_interv, answer_list_interv = trainer.test(0, seq_dic['num_users'])
    # train model
    else:
        early_stopping = EarlyStopping(args.checkpoint_path, logger=logger, patience=args.patience, verbose=True)
        stage2_epoch_times = []
        stage2_epoch_peak_memory_gb = []

        for epoch in range(args.epochs):
            # Reset peak stats each epoch so validation/test memory is not counted as training peak.
            if args.cuda_condition:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            epoch_start = time.perf_counter()
            trainer.train(epoch, seq_dic['num_users'], args.TE_model)

            if args.cuda_condition:
                torch.cuda.synchronize(device)
            stage2_epoch_times.append(time.perf_counter() - epoch_start)

            if args.cuda_condition:
                stage2_epoch_peak_memory_gb.append(
                    torch.cuda.max_memory_allocated(device) / (1024 ** 3)
                )

            interv_test_score, test_score, pred_list_interv, answer_list_interv = trainer.valid(0)
            if args.TE_model:
                early_stopping(np.array(test_score[-1:]), trainer.model)
            else:
                interv_err = interv_metric_event(pred_list_interv, answer_list_interv, logger) if use_event else interv_metric(pred_list_interv, answer_list_interv, logger)
                early_stopping(np.array(interv_err), trainer.model)

            if early_stopping.early_stop:
                logger.info("Early stopping")
                break

        # Summarize before the final test so the test pass does not pollute stage-2 memory stats.
        log_stage2_efficiency(
            stage2_epoch_times,
            stage2_epoch_peak_memory_gb,
            args,
            logger,
        )

        print('args checkpoint_path: ', args.checkpoint_path)

        logger.info("---------------Test Score---------------")
        trainer.model.load_state_dict(torch.load(args.checkpoint_path))
        interv_test_score, test_score, pred_list_interv, answer_list_interv = trainer.test(0, seq_dic['num_users'])

    if args.TE_model:
        pass
    else:
        interv_err = interv_metric_event(pred_list_interv, answer_list_interv, logger, ratio=0.2) if use_event else interv_metric(pred_list_interv, answer_list_interv, logger, ratio=0.2)

    logger.info(args.train_name)


main()
