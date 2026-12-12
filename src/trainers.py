import tqdm
import torch
import numpy as np
from collections import defaultdict

from torch.optim import Adam
from metrics import recall_at_k, ndcg_k, interv_metric
from sklearn.metrics import roc_auc_score, average_precision_score

class Trainer_rec:
    def __init__(self, model, train_dataloader, eval_dataloader, test_dataloader,interv_dataloader, args, logger):
        super(Trainer_rec, self).__init__()

        self.args = args
        self.num_users = args.num_users
        self.item_size = args.item_size
        self.logger = logger
        self.cuda_condition = torch.cuda.is_available() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model
        if self.cuda_condition:
            self.model.cuda()

        # Setting the train and test data loader
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader
        self.interv_dataloader = interv_dataloader

        # self.data_name = self.args.data_name
        betas = (self.args.adam_beta1, self.args.adam_beta2)
        self.optim = Adam(self.model.parameters(), lr=self.args.lr, betas=betas, weight_decay=self.args.weight_decay)

        self.logger.info(f"Total Parameters: {sum([p.nelement() for p in self.model.parameters()])}")

    def train(self, epoch, TE_model = False):
        self.iteration(epoch, self.train_dataloader, self.num_users, self.interv_dataloader, TE_model, train=True)

    def valid(self, epoch):
        self.args.train_matrix = self.args.valid_rating_matrix
        return self.iteration(epoch, self.eval_dataloader, self.num_users, self.interv_dataloader, TE_model = False, train=False)

    def test(self, epoch, num_users, ratio = 0.2):
        self.args.train_matrix = self.args.test_obs_matrix
        return self.iteration(epoch, self.test_dataloader, num_users, self.interv_dataloader, TE_model = False, train=False, ratio=ratio)

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        original_state_dict = self.model.state_dict()
        self.logger.info(original_state_dict.keys())
        new_dict = torch.load(file_name, map_location=self.device)
        self.logger.info(new_dict.keys())
        for key in new_dict:
            original_state_dict[key]=new_dict[key]
        self.model.load_state_dict(original_state_dict)

    def predict_full(self, seq_out):
        # [item_num hidden_size]
        test_item_emb = self.model.item_embeddings.weight
        # [batch hidden_size ]
        # import pdb; pdb.set_trace()
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred

    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg = [], []
        for k in [5, 10, 15, 20]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
        post_fix = {
            "Epoch": epoch,
            "HR@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "HR@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "HR@20": '{:.4f}'.format(recall[3]), "NDCG@20": '{:.4f}'.format(ndcg[3])
        }
        self.logger.info(post_fix)

        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[3], ndcg[3]], str(post_fix)
    
    def get_bootstrap(self, BCE_score, AHR01_score, AHR02_score, AHR05_score, AUC_score):

        post_fix = {
            "Avg. BCE": '{:.4f}'.format(np.mean(BCE_score)), "std, BCE": '{:.4f}'.format(np.std(BCE_score)),
            "Avg. AHR01": '{:.4f}'.format(np.mean(AHR01_score)), "std, AHR01": '{:.4f}'.format(np.std(AHR01_score)),
            "Avg. AHR02": '{:.4f}'.format(np.mean(AHR02_score)), "std, AHR02": '{:.4f}'.format(np.std(AHR02_score)),
            "Avg. AHR05": '{:.4f}'.format(np.mean(AHR05_score)), "std, AHR05": '{:.4f}'.format(np.std(AHR05_score)),
            "Avg. AUC": '{:.4f}'.format(np.mean(AUC_score)), "std, AUC": '{:.4f}'.format(np.std(AUC_score))
        }
        self.logger.info(post_fix)

        return [np.mean(BCE_score),np.std(BCE_score), np.mean(AHR01_score), np.std(AHR01_score), 
                np.mean(AHR02_score), np.std(AHR02_score),np.mean(AHR05_score), np.std(AHR05_score),
                np.mean(AUC_score), np.std(AUC_score)], str(post_fix)
    

    def iteration(self, epoch, dataloader, num_users, interv_test_dataloader, TE_model = False, train=True, obs_test = True, interv_test = True, ratio = 0.2):

        str_code = "train" if train else "test"
        # Setting the tqdm progress bar
        # rec_data_iter = enumerate(dataloader)
        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Mode_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}")
        
        if train:
            self.model.train()
            rec_loss = 0.0

            for i, batch in rec_data_iter:
                # 0. batch_data will be sent into the device(GPU or CPU)
                batch = tuple(t.to(self.device) for t in batch)

                user_ids, input_ids, answers, neg_answer, same_target = batch
                if self.args.TE_model:
                    loss = self.model.calculate_loss_treatment(input_ids, answers, neg_answer, same_target, user_ids)
                else:
                    loss = self.model.calculate_loss(input_ids, answers, neg_answer, same_target, user_ids)
                    
                self.optim.zero_grad()
                loss.backward()
                self.optim.step()
                rec_loss += loss.item()

            post_fix = {
                "epoch": epoch,
                "rec_loss": '{:.4f}'.format(rec_loss / len(rec_data_iter)),
            }

            if (epoch + 1) % self.args.log_freq == 0:
                self.logger.info(str(post_fix))

        else:
            # test or validation
            self.model.eval()
            pred_list_obs = None
            answer_list_obs = None
            above_threshold = 0.

            pred_list_interv = None
            answer_list_interv = None
            interv_scores = None
            prob_list_interv = None
            BCE_score = []
            AHR01_score = []
            AHR02_score = []
            AHR05_score = []
            AUC_score = []

            interv_data_iter = enumerate(interv_test_dataloader) if interv_test_dataloader is not None else None

            for i, batch in rec_data_iter:
                batch = tuple(t.to(self.device) for t in batch)
                # user_ids, rec_ids, rec_quest, dec_input, user_seq, answers, last_seq = batch
                user_ids, input_ids, answers, _, _ = batch
                
                recommend_output = self.model.predict(input_ids, user_ids)
                recommend_output = recommend_output[:, -1, :]# recommended
                
                rating_pred = self.predict_full(recommend_output)
                rating_pred_np = rating_pred.cpu().data.numpy().copy()
                batch_user_index = user_ids.cpu().numpy()
                
                try:
                    rating_pred_np[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                except: # bert4rec
                    rating_pred_np = rating_pred_np[:, :-1]
                    rating_pred_np[self.args.train_matrix[batch_user_index].toarray() > 0] = 0

                # ind: get indices for largest 20 values
                # reference: https://stackoverflow.com/a/23734295, https://stackoverflow.com/a/20104162
                # argpartition time complexity O(n)  argsort O(nlogn)
                # The minus sign "-" indicates a larger value.
                ind = np.argpartition(rating_pred_np, -20)[:, -20:]
                # Take the corresponding values from the corresponding dimension 
                # according to the returned subscript to get the sub-table of each row of topk
                arr_ind = rating_pred_np[np.arange(len(rating_pred_np))[:, None], ind]
                # Sort the sub-tables in order of magnitude.
                arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred_np)), ::-1]
                # retrieve the original subscript from index again
                batch_pred_list = ind[np.arange(len(rating_pred_np))[:, None], arr_ind_argsort]
                if i == 0:
                    pred_list_obs = batch_pred_list
                    answer_list_obs = answers.cpu().data.numpy()
                else:
                    pred_list_obs = np.append(pred_list_obs, batch_pred_list, axis=0)
                    answer_list_obs = np.append(answer_list_obs, answers.cpu().data.numpy(), axis=0)

                if obs_test == True:
                    for usr, ans in enumerate(answers.cpu().data.numpy()):
                        # hitting ratio
                        if ans in batch_pred_list[usr]:
                            above_threshold += 1
            
            # test_info = {
            # "Epoch": epoch,
            # "Above threshold": "{:.4f}".format(above_threshold/num_users)}
            # self.logger.info(test_info)

            scores, result_info = self.get_full_sort_score(epoch, answer_list_obs, pred_list_obs)
                
            if interv_test and interv_test_dataloader is not None:
                for i, batch in interv_data_iter:
                    batch = tuple(t.to(self.device) for t in batch)
                    user_ids, rec_ids, rec_quest, dec_input, user_seq, answers, last_seq = batch

                    # need to work on input of the model from interventional data
                    recommend_output = self.model.predict(user_seq, user_ids)
                    recommend_output = recommend_output[:, -1, :] # recommended output
                    
                    rating_pred = self.predict_full(recommend_output)
                    rating_pred_np = rating_pred.cpu().data.numpy().copy()
                    batch_user_index = user_ids.cpu().numpy()

                    try:
                        rating_pred_np[self.args.test_rating_matrix[batch_user_index].toarray() > 0] = 0
                    except: # bert4rec
                        rating_pred_np = rating_pred_np[:, :-1]
                        rating_pred_np[self.args.test_rating_matrix[batch_user_index].toarray() > 0] = 0
                    
                    A = int(self.item_size * ratio)

                    ind = np.argpartition(rating_pred_np, -A)[:, -A:]
                    arr_ind = rating_pred_np[np.arange(len(rating_pred_np))[:, None], ind]
                    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred_np)), ::-1]
                    batch_pred_list = ind[np.arange(len(rating_pred_np))[:, None], arr_ind_argsort]

                    pred_step = len(rec_quest[0])

                    for step in range(pred_step):
                        dec_pred = []
                        for usr, ans in enumerate(rec_quest[:,step].cpu().data.numpy()):
                            # if the recommended is in the top 20, count it as dec = 1, otherwise 0
                            # print("usr and ans: ", usr, ans, batch_pred_list.shape)
                            if ans in batch_pred_list[usr]:
                                dec_pred.append(1)
                            else:
                                dec_pred.append(0)
                        
                        if step == 0:
                            prob_rec = (np.array(dec_pred)).reshape(-1,1)
                        else:
                            prob_rec = np.append(prob_rec, (np.array(dec_pred)).reshape(-1,1), axis=1)
                    
                    sorted_ind = np.argsort(rating_pred_np, axis=1)[:, ::-1]  # Sort indices by descending scores
                    prob = []  # Initialize to store the indices of ground truth in sorted predictions

                    for step in range(pred_step):
                        step_indices = []  # Store indices of ground truth for this step

                        for usr, ans in enumerate(rec_quest[:, step].cpu().data.numpy()):
                            # Find the position of the correct answer in the sorted predictions
                            if ans in sorted_ind[usr]:
                                index = np.where(sorted_ind[usr] == ans)[0][0]  # Get the index of `ans` in the sorted list
                                step_indices.append((self.item_size - index)/np.float32(self.item_size))
                            else:
                                step_indices.append(0)  # If not found, assign -1 (optional, depends on your use case)
                        
                        prob.append(step_indices)  # Append the indices for this step

                    # Convert the results to a numpy array for easier processing if needed
                    prob = np.array(prob).T  # Transpose to match the user-step structure


                    if i == 0:
                        prob_list_interv = prob
                        pred_list_interv = prob_rec
                        answer_list_interv = answers.cpu().detach().numpy()
                    else:
                        prob_list_interv = np.append(prob_list_interv, prob, axis = 0)
                        pred_list_interv = np.append(pred_list_interv, prob_rec, axis = 0)
                        answer_list_interv = np.append(answer_list_interv, answers.cpu().detach().numpy(), axis = 0)
                    
                    BCE, AHR01, AHR02, AHR05, AUC = interv_metric(prob, answers.cpu().detach().numpy())

                    BCE_score.append(BCE)
                    AHR01_score.append(AHR01)
                    AHR02_score.append(AHR02)
                    AHR05_score.append(AHR05)
                    AUC_score.append(AUC)

            if interv_test and interv_test_dataloader is not None:
                interv_scores, log_info = self.get_bootstrap(BCE_score, AHR01_score, AHR02_score, AHR05_score, AUC_score)
            else:
                interv_scores, log_info = None, ""

            return interv_scores, scores, prob_list_interv, pred_list_interv, answer_list_interv


class Trainer_csrec:
    def __init__(self, model, train_dataloader, eval_dataloader, test_dataloader, args, logger):
        super(Trainer_csrec, self).__init__()

        self.args = args
        self.logger = logger
        self.num_users = args.num_users
        self.item_size = args.item_size
        self.cuda_condition = torch.cuda.is_available() and not self.args.no_cuda
        self.device = torch.device("cuda" if self.cuda_condition else "cpu")

        self.model = model
        if self.cuda_condition:
            self.model.cuda()

        # Setting the train and test data loader
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.test_dataloader = test_dataloader

        betas = (self.args.adam_beta1, self.args.adam_beta2)

        if getattr(args, 'use_cadsrec', False):
            # CADSRec: main-model optimizer (excludes discriminator params)
            main_params = [p for n, p in self.model.named_parameters()
                           if 'discriminator' not in n and p.requires_grad]
            self.optim = Adam(main_params, lr=self.args.lr, betas=betas,
                              weight_decay=self.args.weight_decay)
            # Separate discriminator optimizer (None if there are no discriminator params)
            disc_params = [p for n, p in self.model.named_parameters()
                           if 'discriminator' in n and p.requires_grad]
            # Keep discriminator param refs for freezing during the generator step and for config logging
            self.disc_param_refs = disc_params
            if disc_params:
                disc_lr = getattr(args, 'disc_lr', self.args.lr)
                self.disc_optim = Adam(disc_params, lr=disc_lr, betas=betas)
            else:
                self.disc_optim = None
        else:
            self.optim = Adam(self.model.parameters(), lr=self.args.lr,
                              betas=betas, weight_decay=self.args.weight_decay)
            self.disc_optim = None
            self.disc_param_refs = []

        self.logger.info(f"Total Parameters: {sum([p.nelement() for p in self.model.parameters()])}")

        # Full experiment-config log (avoid confusing Raw/NoDisc/diagnostic checkpoints)
        if getattr(args, 'use_cadsrec', False):
            n_disc_params = sum(p.nelement() for p in self.disc_param_refs)
            self.logger.info("===== CADSRec Experiment Config =====")
            self.logger.info(
                "seed=%s dataset_format=%s obs_mode=%s train_sampling=%s model_type=%s",
                getattr(args, 'seed', None), getattr(args, 'dataset_format', 'interv'),
                getattr(args, 'obs_mode', 'frozen'), getattr(args, 'train_sampling', 'balanced'),
                getattr(args, 'model_type', None),
            )
            self.logger.info(
                "load_pretrain_model=%s train_name=%s",
                getattr(args, 'load_pretrain_model', None), getattr(args, 'train_name', None),
            )
            self.logger.info(
                "beta_gen=%s disc_lr=%s warmup_epochs=%s alpha_causal=%s",
                getattr(args, 'beta_gen', 0.01), getattr(args, 'disc_lr', 1e-3),
                getattr(args, 'warmup_epochs', 5), getattr(args, 'alpha_causal', 1.0),
            )
            self.logger.info(
                "disc_alignment_space=%s disc_normalization=%s",
                getattr(args, 'disc_alignment_space', 'decision'),
                getattr(args, 'disc_normalization', 'spectral'),
            )
            disc_configured = self.disc_optim is not None
            adversarial_enabled = (
                self.disc_optim is not None
                and getattr(args, 'beta_gen', 0.01) > 0
            )
            self.logger.info(
                "disc_trainable_params=%d disc_configured=%s adversarial_enabled=%s",
                n_disc_params, disc_configured, adversarial_enabled,
            )
            self.logger.info("=============================")

    def train(self, epoch, num_users, TE_model):
        self.iteration(epoch, self.train_dataloader, num_users, train=True)

    def valid(self, epoch):
        self.args.train_matrix = self.args.test_obs_matrix
        return self.iteration(epoch, self.eval_dataloader, self.num_users, train=False, obs_test = True, 
                              dec_input_choice = None, interv_test = True)
    

    def test(self, epoch, num_users, obs_test = True, dec_input_choice = None, interv_test = True):
        self.args.train_matrix = self.args.test_obs_matrix
        return self.iteration(epoch, self.test_dataloader, num_users, train=False, obs_test = obs_test,
                              dec_input_choice = dec_input_choice, interv_test = interv_test, bootstrap = True)

    def save(self, file_name):
        torch.save(self.model.cpu().state_dict(), file_name)
        self.model.to(self.device)

    def load(self, file_name):
        original_state_dict = self.model.state_dict()
        self.logger.info(original_state_dict.keys())
        new_dict = torch.load(file_name, map_location=self.device)
        self.logger.info(new_dict.keys())
        for key in new_dict:
            original_state_dict[key]=new_dict[key]
        self.model.load_state_dict(original_state_dict)

    def predict_full(self, seq_out):
        # CADSRecModel observational inference reuses the pretrain_model's item_embeddings
        if getattr(self.args, 'use_cadsrec', False):
            test_item_emb = self.model.pretrain_model.item_embeddings.weight
        else:
            test_item_emb = self.model.item_embeddings.weight
        rating_pred = torch.matmul(seq_out, test_item_emb.transpose(0, 1))
        return rating_pred
    
    def get_full_sort_score(self, epoch, answers, pred_list):
        recall, ndcg = [], []
        for k in [5, 10, 15, 20]:
            recall.append(recall_at_k(answers, pred_list, k))
            ndcg.append(ndcg_k(answers, pred_list, k))
        post_fix = {
            "Epoch": epoch,
            "HR@5": '{:.4f}'.format(recall[0]), "NDCG@5": '{:.4f}'.format(ndcg[0]),
            "HR@10": '{:.4f}'.format(recall[1]), "NDCG@10": '{:.4f}'.format(ndcg[1]),
            "HR@20": '{:.4f}'.format(recall[3]), "NDCG@20": '{:.4f}'.format(ndcg[3])
        }
        self.logger.info(post_fix)

        return [recall[0], ndcg[0], recall[1], ndcg[1], recall[3], ndcg[3]], str(post_fix)
    
    def get_bootstrap(self, BCE_score, AHR01_score, AHR02_score, AHR05_score, AUC_score):

        post_fix = {
            "Avg. BCE": '{:.4f}'.format(np.mean(BCE_score)), "std, BCE": '{:.4f}'.format(np.std(BCE_score)),
            "Avg. AHR01": '{:.4f}'.format(np.mean(AHR01_score)), "std, AHR01": '{:.4f}'.format(np.std(AHR01_score)),
            "Avg. AHR02": '{:.4f}'.format(np.mean(AHR02_score)), "std, AHR02": '{:.4f}'.format(np.std(AHR02_score)),
            "Avg. AHR05": '{:.4f}'.format(np.mean(AHR05_score)), "std, AHR05": '{:.4f}'.format(np.std(AHR05_score)),
            "Avg. AUC": '{:.4f}'.format(np.mean(AUC_score)), "std, AUC": '{:.4f}'.format(np.std(AUC_score))
        }
        self.logger.info(post_fix)

        return [np.mean(BCE_score),np.std(BCE_score), np.mean(AHR01_score), np.std(AHR01_score), 
                np.mean(AHR02_score), np.std(AHR02_score),np.mean(AHR05_score), np.std(AHR05_score),
                np.mean(AUC_score), np.std(AUC_score)], str(post_fix)

    def log_interv_metrics(self, user_ids, probs, labels, bootstrap=False, n_boot=1000, seed=42):
        """Summarize interventional metrics: global point estimates + (optional) user-level bootstrap 95% CI.

        Resamples by user (not batch) with replacement to estimate confidence intervals, so that
        between-batch standard deviation is not mistaken for a statistical CI. Bootstrap is only
        enabled in the test phase.
        """
        user_ids = np.asarray(user_ids, dtype=np.int64).ravel()
        probs = np.asarray(probs, dtype=np.float64).ravel()
        labels = np.asarray(labels, dtype=np.float64).ravel()

        pc = np.clip(probs, 1e-12, 1 - 1e-12)
        bce = float(np.mean(-(labels * np.log(pc) + (1 - labels) * np.log(1 - pc))))
        if len(np.unique(labels)) < 2:
            auc = 0.5
            pr_auc = float(labels.mean())
        else:
            auc = float(roc_auc_score(labels, probs))
            pr_auc = float(average_precision_score(labels, probs))

        if not bootstrap:
            self.logger.info(
                "interv: AUC=%.4f PR-AUC=%.4f BCE=%.4f (n=%d)" % (auc, pr_auc, bce, len(labels))
            )
            return [auc, pr_auc, bce], "AUC=%.4f PR-AUC=%.4f BCE=%.4f" % (auc, pr_auc, bce)

        rng = np.random.RandomState(seed)
        uniq_users = np.unique(user_ids)
        n_users = len(uniq_users)
        user_idx_arrays = defaultdict(list)
        for idx, u in enumerate(user_ids):
            user_idx_arrays[int(u)].append(idx)
        user_idx_arrays = {u: np.asarray(v, dtype=np.int64) for u, v in user_idx_arrays.items()}

        boot_auc, boot_pr, boot_bce = [], [], []
        for _ in range(n_boot):
            sampled = rng.choice(uniq_users, size=n_users, replace=True)
            idxs = np.concatenate([user_idx_arrays[int(u)] for u in sampled])
            p = probs[idxs]
            y = labels[idxs]
            if len(np.unique(y)) < 2:
                boot_auc.append(0.5)
                boot_pr.append(float(y.mean()))
            else:
                boot_auc.append(float(roc_auc_score(y, p)))
                boot_pr.append(float(average_precision_score(y, p)))
            pc_b = np.clip(p, 1e-12, 1 - 1e-12)
            boot_bce.append(float(np.mean(-(y * np.log(pc_b) + (1 - y) * np.log(1 - pc_b)))))

        auc_lo, auc_hi = np.percentile(boot_auc, [2.5, 97.5])
        pr_lo, pr_hi = np.percentile(boot_pr, [2.5, 97.5])
        bce_lo, bce_hi = np.percentile(boot_bce, [2.5, 97.5])

        self.logger.info(
            "interv (user-level bootstrap, n_boot=%d, n_users=%d): "
            "AUC=%.4f [%.4f, %.4f] | PR-AUC=%.4f [%.4f, %.4f] | BCE=%.4f [%.4f, %.4f]"
            % (n_boot, n_users, auc, auc_lo, auc_hi, pr_auc, pr_lo, pr_hi, bce, bce_lo, bce_hi)
        )
        return [auc, pr_auc, bce], (
            "AUC=%.4f[%.4f,%.4f] PR-AUC=%.4f[%.4f,%.4f] BCE=%.4f[%.4f,%.4f]"
            % (auc, auc_lo, auc_hi, pr_auc, pr_lo, pr_hi, bce, bce_lo, bce_hi)
        )

    def iteration(self, epoch, dataloader, num_users, train=True, obs_test = True, dec_input_choice = "rating", interv_test = True, cutoff = 0.85, bootstrap = False):

        str_code = "train" if train else "test"
        # Setting the tqdm progress bar
        # rec_data_iter = enumerate(dataloader)
        rec_data_iter = tqdm.tqdm(enumerate(dataloader),
                                  desc="Mode_%s:%d" % (str_code, epoch),
                                  total=len(dataloader),
                                  bar_format="{l_bar}{r_bar}")
        
        if train:
            self.model.train()
            rec_loss = 0.0
            bce_loss = 0.0
            constraint_loss = 0.0

            for i, batch in rec_data_iter:
                # 0. batch_data will be sent into the device(GPU or CPU)
                batch = tuple(t.to(self.device) for t in batch)

                if self.args.TE_model:
                    user_ids, user_seq, answers, neg_answer, same_target = batch
                    loss = self.model.calculate_loss_treatment(user_seq, answers, same_target, user_ids, self.device)
                    bce = loss
                    constraint = loss
                elif getattr(self.args, 'use_cadsrec', False):
                    # ── CADSRec alternating optimization ──────────
                    user_ids, rec_ids, dec_input, user_seq, answers, same_target = batch

                    # Progressive adversarial weight (warmup)
                    warmup_epochs = getattr(self.args, 'warmup_epochs', 5)
                    if epoch < warmup_epochs:
                        beta_effective = 0.0
                    else:
                        beta_effective = getattr(self.args, 'beta_gen', 0.01)

                    # Step 1: update the discriminator (if present and beta_effective > 0)
                    if self.disc_optim is not None and beta_effective > 0:
                        self.disc_optim.zero_grad()
                        loss_disc = self.model.discriminator_loss(
                            rec_ids, dec_input, user_seq, user_ids, self.device)
                        loss_disc.backward()
                        self.disc_optim.step()
                    else:
                        loss_disc = torch.tensor(0., device=self.device)

                    # Step 2: update the main model (freeze discriminator params during the generator step).
                    # Freezing discriminator params does NOT detach the graph: D(interv) is still
                    # differentiable w.r.t. prob_rec, so generator gradients flow to the main model.
                    # try/finally restores the discriminator params on any exception.
                    freeze_disc = bool(self.disc_param_refs and beta_effective > 0)
                    if freeze_disc:
                        for p in self.disc_param_refs:
                            p.requires_grad_(False)

                    try:
                        self.optim.zero_grad()
                        loss, bce, constraint, loss_gen, _ = self.model.calculate_loss(
                            rec_ids, dec_input, user_seq, answers, same_target, user_ids, self.device,
                            alpha0=1., alpha1=getattr(self.args, 'alpha_causal', 1.),
                            beta=beta_effective,
                            lambda1=getattr(self.args, 'lambda1', 1e-4),
                        )
                        loss.backward()
                        self.optim.step()
                    finally:
                        if freeze_disc:
                            for p in self.disc_param_refs:
                                p.requires_grad_(True)

                    # Accumulate loss components for logging
                    if not hasattr(self, '_gen_loss_accum'):
                        self._gen_loss_accum = 0.
                        self._disc_loss_accum = 0.
                    self._gen_loss_accum  += loss_gen.item()
                    self._disc_loss_accum += loss_disc.item()
                else:
                    # ── Original CSRec ──────────────────────────
                    user_ids, rec_ids, dec_input, user_seq, answers, same_target = batch
                    loss, bce, constraint = self.model.calculate_loss(rec_ids, dec_input, user_seq, answers, same_target, user_ids, self.device, alpha0 = 1., alpha1 = 1.)
                    self.optim.zero_grad()
                    loss.backward()
                    self.optim.step()

                rec_loss += loss.item()
                bce_loss += bce.item()
                constraint_loss += constraint.item()

            if getattr(self.args, 'use_cadsrec', False):
                warmup_epochs = getattr(self.args, 'warmup_epochs', 5)
                beta_eff_this_epoch = 0.0 if epoch < warmup_epochs else getattr(self.args, 'beta_gen', 0.01)
                post_fix = {
                    "epoch": epoch,
                    "beta_effective":  '{:.4g}'.format(beta_eff_this_epoch),
                    "total_loss":      '{:.4f}'.format(rec_loss / len(rec_data_iter)),
                    "bce_loss":        '{:.4f}'.format(bce_loss / len(rec_data_iter)),
                    "constraint_loss": '{:.4f}'.format(constraint_loss / len(rec_data_iter)),
                    "gen_loss":        '{:.4f}'.format(self._gen_loss_accum / len(rec_data_iter)),
                    "disc_loss":       '{:.4f}'.format(self._disc_loss_accum / len(rec_data_iter)),
                }
                self._gen_loss_accum  = 0.
                self._disc_loss_accum = 0.
            else:
                post_fix = {
                    "epoch": epoch,
                    "rec_loss": '{:.4f}'.format(rec_loss / len(rec_data_iter)),
                    "bce_loss": '{:.4f}'.format(bce_loss / len(rec_data_iter)),
                    "constraint_loss": '{:.4f}'.format(constraint_loss / len(rec_data_iter))
                }

            if (epoch + 1) % self.args.log_freq == 0:
                self.logger.info(str(post_fix))

        else:
            self.model.eval()

            pred_list_interv = None
            answer_list_interv = None

            pred_list_obs = None
            answer_list_obs = None

            interv_user_ids = None
            BCE_score = []
            AHR01_score = []
            AHR02_score = []
            AHR05_score = []
            AUC_score = []
            use_event = getattr(self.args, 'dataset_format', 'interv') in (
                'kuairand_event', 'amazon_semisyn_event')
            
            for i, batch in rec_data_iter:
                batch = tuple(t.to(self.device) for t in batch)

                if self.args.TE_model:
                    user_ids, user_seq, last_seq, neg_answer, same_target = batch
                    interv_test = False
                else:
                    user_ids, rec_ids, rec_quest, dec_input, user_seq, answers, last_seq = batch

                if obs_test == True:
                    # Observational metrics reuse the pretrained backbone (both the query and the item table come from the backbone),
                    # Ensure CSRec and CADSRec are comparable under the same HR@10/NDCG@10 protocol.
                    recommend_output = self.model.pretrain_model.predict(user_seq, user_ids)
                    if isinstance(recommend_output, tuple):
                        recommend_output = recommend_output[0]
                    recommend_output = recommend_output[:, -1, :] # recommended output
                    rating_pred = torch.matmul(
                        recommend_output,
                        self.model.pretrain_model.item_embeddings.weight.transpose(0, 1),
                    )
                    rating_pred_np = rating_pred.cpu().data.numpy().copy()
                    batch_user_index = user_ids.cpu().numpy()

                    sigmoid = torch.nn.Sigmoid()
                    prob_all = sigmoid(rating_pred)

                    ind_range = (torch.arange(0,len(last_seq))).to(self.device)
                    inds = torch.concatenate((ind_range.reshape(-1,1),last_seq.reshape(-1,1)), dim=1)
                    prob_rec = prob_all[inds[:,0],inds[:,1]]

                    prob_rec = prob_rec.cpu().detach().numpy()
                    # above_threshold += len(np.argwhere(prob_rec>cutoff))

                    try:
                        rating_pred_np[self.args.train_matrix[batch_user_index].toarray() > 0] = 0
                    except: # bert4rec
                        rating_pred_np = rating_pred_np[:, :-1]
                        rating_pred_np[self.args.train_matrix[batch_user_index].toarray() > 0] = 0

                    # ind: get indices for largest 20 values
                    # reference: https://stackoverflow.com/a/23734295, https://stackoverflow.com/a/20104162
                    # argpartition time complexity O(n)  argsort O(nlogn)
                    # The minus sign "-" indicates a larger value.
                    ind = np.argpartition(rating_pred_np, -20)[:, -20:]
                    # Take the corresponding values from the corresponding dimension 
                    # according to the returned subscript to get the sub-table of each row of topk
                    arr_ind = rating_pred_np[np.arange(len(rating_pred_np))[:, None], ind]
                    # Sort the sub-tables in order of magnitude.
                    arr_ind_argsort = np.argsort(arr_ind)[np.arange(len(rating_pred_np)), ::-1]
                    # retrieve the original subscript from index again
                    batch_pred_list = ind[np.arange(len(rating_pred_np))[:, None], arr_ind_argsort]

                    if i == 0:
                        pred_list_obs = batch_pred_list
                        answer_list_obs = last_seq.cpu().data.numpy()
                    else:
                        pred_list_obs = np.append(pred_list_obs, batch_pred_list, axis=0)
                        answer_list_obs = np.append(answer_list_obs, last_seq.cpu().data.numpy(), axis=0)
                    
                

                if interv_test == True:
                    if getattr(self.args, 'use_cadsrec', False):
                        # CADSRecModel: forward returns a single tensor o_t
                        o_t = self.model.forward(user_seq, rec_ids, dec_input, user_ids)
                        # Backward compatibility: handle the legacy tuple return
                        if isinstance(o_t, tuple):
                            o_t = o_t[0]
                        o_last = o_t[:, -1, :]   # [B, d]

                        pred_step = len(rec_quest[0])
                        for step in range(pred_step):
                            target_ids = rec_quest[:, step]   # [B]
                            prob_step = self.model._predict_prob(o_last, target_ids)  # [B]

                            if step == 0:
                                prob_rec = prob_step.cpu().detach().numpy().reshape(-1, 1)
                            else:
                                prob_rec = np.append(
                                    prob_rec,
                                    prob_step.cpu().detach().numpy().reshape(-1, 1),
                                    axis=1
                                )
                    else:
                        recommend_output = self.model(user_seq, rec_ids, dec_input, user_ids)
                        # Original CSRecModel: use its own item_emb inner product (consistent with training calculate_loss)
                        if isinstance(recommend_output, tuple):
                            recommend_output = recommend_output[0]
                        recommend_output = recommend_output[:, -1, :]

                        rating_pred = torch.matmul(
                            recommend_output,
                            self.model.item_embeddings.weight.transpose(0, 1),
                        )
                        sigmoid = torch.nn.Sigmoid()
                        prob_all = sigmoid(rating_pred)

                        pred_step = len(rec_quest[0])
                        ind_range = (torch.arange(0, len(last_seq))).to(self.device)

                        for step in range(pred_step):
                            inds = torch.concatenate((ind_range.reshape(-1, 1), (rec_quest[:, step]).reshape(-1, 1)), dim=1)
                            prob_rec_j = prob_all[inds[:, 0], inds[:, 1]]
                            if step == 0:
                                prob_rec = prob_rec_j.cpu().detach().numpy().reshape(-1, 1)
                            else:
                                prob_rec = np.append(prob_rec, prob_rec_j.cpu().detach().numpy().reshape(-1, 1), axis=1)

                    if i == 0:
                        pred_list_interv = prob_rec
                        answer_list_interv = answers.cpu().detach().numpy()
                        if use_event:
                            interv_user_ids = user_ids.cpu().detach().numpy()
                    else:
                        pred_list_interv = np.append(pred_list_interv, prob_rec, axis = 0)
                        answer_list_interv = np.append(answer_list_interv, answers.cpu().detach().numpy(), axis = 0)
                        if use_event:
                            interv_user_ids = np.append(interv_user_ids, user_ids.cpu().detach().numpy(), axis = 0)

                    if not use_event:
                        # Legacy synthetic data (interv): keep the original batch-level metrics + get_bootstrap 10-item protocol
                        BCE, AHR01, AHR02, AHR05, AUC = interv_metric(prob_rec, answers.cpu().detach().numpy())
                        BCE_score.append(BCE)
                        AHR01_score.append(AHR01)
                        AHR02_score.append(AHR02)
                        AHR05_score.append(AHR05)
                        AUC_score.append(AUC)

            if interv_test:
                if use_event and interv_user_ids is not None:
                    interv_scores, log_info = self.log_interv_metrics(interv_user_ids, pred_list_interv, answer_list_interv, bootstrap=bootstrap)
                elif not use_event:
                    interv_scores, log_info = self.get_bootstrap(BCE_score, AHR01_score, AHR02_score, AHR05_score, AUC_score)
                else:
                    interv_scores, log_info = None, ""
            else:
                interv_scores, log_info = None, ""
            scores_obs, result_info_obs = self.get_full_sort_score(epoch, answer_list_obs, pred_list_obs)

            return interv_scores, scores_obs, pred_list_interv, answer_list_interv
