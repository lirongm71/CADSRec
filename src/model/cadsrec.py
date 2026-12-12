import copy
import torch
import torch.nn as nn
from model._abstract_model import SequentialRecModel
from model._modules import LayerNorm, BSARecBlock, TransformerEncoder, FMLPRecBlock


class CSRecEncoder(nn.Module):
    """Item encoder reused from CSRec (BSARec-block backbone)."""
    def __init__(self, args):
        super(CSRecEncoder, self).__init__()
        self.args = args
        block = BSARecBlock(args)
        self.blocks = nn.ModuleList(
            [copy.deepcopy(block) for _ in range(args.num_hidden_layers)]
        )

    def forward(self, hidden_states, attention_mask, output_all_encoded_layers=False):
        all_encoder_layers = [hidden_states]
        for layer_module in self.blocks:
            hidden_states = layer_module(hidden_states, attention_mask)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


class FMLPRecEncoder(nn.Module):
    """Item encoder for the FMLPRec backbone."""
    def __init__(self, args):
        super(FMLPRecEncoder, self).__init__()
        self.args = args
        block = FMLPRecBlock(args)
        self.blocks = nn.ModuleList(
            [copy.deepcopy(block) for _ in range(args.num_hidden_layers)]
        )

    def forward(self, hidden_states, output_all_encoded_layers=False):
        all_encoder_layers = [hidden_states]
        for layer_module in self.blocks:
            hidden_states = layer_module(hidden_states)
            if output_all_encoded_layers:
                all_encoder_layers.append(hidden_states)
        if not output_all_encoded_layers:
            all_encoder_layers.append(hidden_states)
        return all_encoder_layers


class ObsAdapter(nn.Module):
    """Observation-distribution adapter.

    A 2-layer MLP with residual connection and LayerNorm that lets the frozen
    backbone's static observational estimate adapt to interventional scenarios.
    """
    def __init__(self, hidden_size, dropout_prob=0.1):
        super(ObsAdapter, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(hidden_size, hidden_size * 2),
            nn.ReLU(),
            nn.Dropout(dropout_prob),
            nn.Linear(hidden_size * 2, hidden_size),
        )
        self.layer_norm = nn.LayerNorm(hidden_size)

    def forward(self, h):
        return self.layer_norm(h + self.net(h))


class DecisionDiscriminator(nn.Module):
    """WGAN-style critic with spectral-normalization regularization.

    Input in decision space: [probability score, item embedding] -> [B, d+1].
    Input in representation space: [hidden state, item embedding] -> [B, 2d].
    Output: real-valued score [B] (no sigmoid).

    Only the first two linear layers are spectral-normalized; the final
    Linear(hidden//2, 1) is not, so this is a spectral-normalization *regularized*
    critic rather than a strictly 1-Lipschitz one.
    """
    def __init__(self, hidden_size, alignment_space='decision', normalization='spectral'):
        super(DecisionDiscriminator, self).__init__()
        self.alignment_space = alignment_space
        input_dim = hidden_size + 1 if alignment_space == 'decision' else hidden_size * 2

        def make_linear(in_dim, out_dim):
            layer = nn.Linear(in_dim, out_dim)
            if normalization == 'spectral':
                layer = nn.utils.spectral_norm(layer)
            return layer

        self.net = nn.Sequential(
            make_linear(input_dim, hidden_size),
            nn.LeakyReLU(0.2),
            make_linear(hidden_size, hidden_size // 2),
            nn.LeakyReLU(0.2),
            nn.Linear(hidden_size // 2, 1),
        )

    def forward(self, x, item_emb=None):
        # x is either a [B] probability score (decision space) or a [B, d] hidden state.
        if self.alignment_space == 'decision':
            x = torch.cat([x.unsqueeze(-1), item_emb], dim=-1)   # [B, d+1]
        else:
            x = torch.cat([x, item_emb], dim=-1)                 # [B, 2d]
        return self.net(x).squeeze(-1)                           # [B]


class CADSRecModel(SequentialRecModel):
    """CADSRec: CSRec + ObsAdapter + decision-space adversarial alignment."""

    def __init__(self, args, pretrain_model):
        super(CADSRecModel, self).__init__(args)
        self.args = args

        hidden_size = args.hidden_size
        dropout_prob = args.hidden_dropout_prob

        # Base components (same as original CSRec).
        self.LayerNorm = LayerNorm(hidden_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout_prob)

        # Item encoder (same as original CSRec).
        model_type_lower = args.model_type.lower()
        if model_type_lower == 'bsarec':
            self.item_encoder = CSRecEncoder(args)
        elif model_type_lower == 'fmlprec':
            self.item_encoder = FMLPRecEncoder(args)
        else:
            self.item_encoder = TransformerEncoder(args)

        # Improvement 1: observation-distribution adapter (--disable_obs_adapter to disable).
        self.use_obs_adapter = not getattr(args, 'disable_obs_adapter', False)
        self.obs_adapter = ObsAdapter(hidden_size, dropout_prob=0.1) if self.use_obs_adapter else None

        # Improvement 2+3: decision-space discriminator (spectral normalization, no gradient penalty).
        self.disc_alignment_space = getattr(args, 'disc_alignment_space', 'decision')
        self.disc_normalization = getattr(args, 'disc_normalization', 'spectral')
        self.discriminator = DecisionDiscriminator(
            hidden_size,
            alignment_space=self.disc_alignment_space,
            normalization=self.disc_normalization,
        )

        self.apply(self.init_weights)

        # Freeze the pretrained backbone.
        self.pretrain_model = pretrain_model
        for param in self.pretrain_model.parameters():
            param.requires_grad = False

    def forward(self, user_seq, rec_ids, decision_input, user_ids=None,
                all_sequence_output=False):
        extended_attention_mask = self.get_attention_mask(rec_ids)
        sequence_emb = self.add_position_rec_decision_embedding(
            user_seq, rec_ids, decision_input
        )

        model_type_lower = self.args.model_type.lower()
        if model_type_lower == 'fmlprec':
            item_encoded_layers = self.item_encoder(
                sequence_emb, output_all_encoded_layers=True
            )
        else:
            item_encoded_layers = self.item_encoder(
                sequence_emb, extended_attention_mask,
                output_all_encoded_layers=True
            )

        if all_sequence_output:
            return item_encoded_layers
        return item_encoded_layers[-1]

    def predict(self, input_ids, user_ids, all_sequence_output=False):
        """Observational inference: reuse the frozen pretrained backbone."""
        return self.pretrain_model.predict(input_ids, user_ids, all_sequence_output)

    def _predict_prob(self, seq_out_last, target_ids):
        """Same as CSRec: seq_out @ item_emb.T, then pick the target-item probability."""
        item_emb = self.item_embeddings.weight
        scores = torch.matmul(seq_out_last, item_emb.T)
        prob_all = torch.sigmoid(scores)
        ind_range = torch.arange(len(target_ids), device=target_ids.device)
        target_clamped = target_ids.clamp(0, item_emb.size(0) - 1)
        return prob_all[ind_range, target_clamped]

    def obs_emb(self, rec_ids, decision_input, input_ids, user_ids=None):
        """Observational-distribution estimate (passed through ObsAdapter)."""
        combine_input = input_ids.clone()
        combine_input[:, :-1] = combine_input[:, 1:]
        combine_input[:, -1] = rec_ids[:, -1]

        obs_dec_1 = self.pretrain_model.predict(combine_input, user_ids)
        obs_dec_0 = self.pretrain_model.predict(input_ids, user_ids)

        if self.use_obs_adapter:
            obs_dec_1 = self.obs_adapter(obs_dec_1)
            obs_dec_0 = self.obs_adapter(obs_dec_0)

        return obs_dec_0, obs_dec_1

    def calculate_loss(self, rec_ids, decision_input, input_ids, answers,
                       same_target, user_ids, device,
                       alpha0=1., alpha1=1., beta=0., lambda1=1e-4):
        sigmoid = torch.nn.Sigmoid()
        softmax = nn.Softmax(dim=1)
        item_emb = self.item_embeddings.weight
        item_emb_base = self.pretrain_model.item_embeddings.weight

        # ---- f_{t-1} ----
        rec_ids_prev = rec_ids.clone()
        rec_ids_prev[:, 2:] = rec_ids[:, :-2]
        rec_ids_prev[:, :2] = 0
        dec_input_prev = decision_input.clone()
        dec_input_prev[:, 1:] = decision_input[:, :-1]
        dec_input_prev[:, :1] = 0

        emb_prev = self.forward(input_ids, rec_ids_prev, dec_input_prev, user_ids)
        emb_prev = emb_prev[:, -1, :]
        prob_prev_all = sigmoid(torch.matmul(emb_prev, item_emb.T))
        rec_inds_prev = rec_ids[:, -2]
        ind_range = torch.arange(len(rec_inds_prev), device=device)
        inds_prev = torch.stack([ind_range, rec_inds_prev], dim=1)
        prob_rec_prev = prob_prev_all[inds_prev[:, 0], inds_prev[:, 1]]

        # ---- observational distribution (through ObsAdapter) ----
        obs_emb_t_0, obs_emb_t_1 = self.obs_emb(rec_ids, decision_input, input_ids, user_ids)
        obs_emb_t_0 = obs_emb_t_0[:, -1, :]
        obs_emb_t_1 = obs_emb_t_1[:, -1, :]

        dec_0 = softmax(torch.matmul(obs_emb_t_0, item_emb_base.T))
        dec_1 = softmax(torch.matmul(obs_emb_t_1, item_emb_base.T))

        rec_inds_prev_clamped = rec_inds_prev.clamp(0, dec_0.size(1) - 1)
        inds_prev_clamped = torch.stack([ind_range, rec_inds_prev_clamped], dim=1)
        prob_dec_0 = dec_0[inds_prev_clamped[:, 0], inds_prev_clamped[:, 1]]
        prob_dec_1 = dec_1[inds_prev_clamped[:, 0], inds_prev_clamped[:, 1]]

        constraint_rhs = prob_dec_1 * prob_rec_prev + prob_dec_0 * (1. - prob_rec_prev)

        # ---- f_t ----
        rec_ids_t = rec_ids.clone()
        rec_ids_t[:, 1:] = rec_ids[:, :-1]
        rec_ids_t[:, :1] = 0
        emb_t = self.forward(input_ids, rec_ids_t, decision_input, user_ids)
        emb_t = emb_t[:, -1, :]
        prob_all = sigmoid(torch.matmul(emb_t, item_emb.T))
        rec_inds = rec_ids[:, -1]
        ind_range2 = torch.arange(len(rec_inds), device=device)
        inds = torch.stack([ind_range2, rec_inds], dim=1)
        prob_rec = prob_all[inds[:, 0], inds[:, 1]]

        # ---- losses ----
        loss_rec = nn.BCELoss()(prob_rec.reshape(-1, 1), answers.float().to(device))
        loss_causal = nn.MSELoss()(prob_rec, constraint_rhs)

        loss_l2 = sum(
            p.pow(2).sum()
            for n, p in self.named_parameters()
            if 'pretrain_model' not in n and 'discriminator' not in n and p.requires_grad
        )

        total = alpha0 * loss_rec + alpha1 * loss_causal + lambda1 * loss_l2

        # ---- L_gen: generator loss (push interventional decisions toward natural preferences) ----
        if beta > 0:
            item_emb_t = item_emb[rec_inds.clamp(0, item_emb.size(0) - 1)]
            if self.disc_alignment_space == 'representation':
                d_interv = self.discriminator(emb_t, item_emb_t)
            else:
                d_interv = self.discriminator(prob_rec, item_emb_t)
            loss_gen = -d_interv.mean()
            total = total + beta * loss_gen
        else:
            loss_gen = torch.tensor(0., device=device)

        return (total, loss_rec, loss_causal,
                loss_gen,
                torch.zeros(prob_rec.size(0), device=device))

    def discriminator_loss(self, rec_ids, decision_input, input_ids, user_ids, device):
        """WGAN discriminator loss: L_disc = E[D(interv, e)] - E[D(obs, e)]."""
        sigmoid = torch.nn.Sigmoid()
        item_emb = self.item_embeddings.weight
        item_emb_base = self.pretrain_model.item_embeddings.weight

        # ---- f_t: main model's interventional decision probability ----
        rec_ids_t = rec_ids.clone()
        rec_ids_t[:, 1:] = rec_ids[:, :-1]
        rec_ids_t[:, :1] = 0
        with torch.no_grad():
            emb_t = self.forward(input_ids, rec_ids_t, decision_input, user_ids)
            emb_t = emb_t[:, -1, :]
            prob_all = sigmoid(torch.matmul(emb_t, item_emb.T))
            rec_inds = rec_ids[:, -1]
            ind_range = torch.arange(len(rec_inds), device=device)
            rec_inds_clamped = rec_inds.clamp(0, item_emb.size(0) - 1)
            f_t = prob_all[ind_range, rec_inds_clamped]
            item_emb_t = item_emb[rec_inds_clamped]

        # ---- f_hat_t: frozen backbone's natural preference probability ----
        with torch.no_grad():
            base_output = self.pretrain_model.predict(input_ids, user_ids)
            base_output = base_output[:, -1, :]
            base_scores = torch.matmul(base_output, item_emb_base.T)
            f_hat_all = sigmoid(base_scores)
            rec_inds_base = rec_inds.clamp(0, item_emb_base.size(0) - 1)
            f_hat_t = f_hat_all[ind_range, rec_inds_base]

        # Both sides are under no_grad; the discriminator updates but its gradients do
        # not flow back to the main model or the frozen backbone.
        if self.disc_alignment_space == 'representation':
            d_interv = self.discriminator(emb_t, item_emb_t)
            d_obs = self.discriminator(base_output, item_emb_t)
        else:
            d_interv = self.discriminator(f_t, item_emb_t)
            d_obs = self.discriminator(f_hat_t, item_emb_t)
        loss_disc = d_interv.mean() - d_obs.mean()

        return loss_disc

    def calculate_loss_treatment(self, input_ids, answers, same_target, user_ids, device):
        """Treatment-effect estimate: P(D_t | D_{t-1}, L)."""
        sigmoid = torch.nn.Sigmoid()

        item_emb = self.item_embeddings.weight
        decision_input = torch.ones_like(input_ids).to(device)
        emb_t = self.forward(input_ids, input_ids, decision_input, user_ids)
        emb_t = emb_t[:, -1, :]
        prob_all = sigmoid(torch.matmul(emb_t, item_emb.transpose(0, 1)))

        ind_range = torch.arange(0, len(answers), device=device)
        inds = torch.cat((ind_range.reshape(-1, 1), answers.reshape(-1, 1)), dim=1)
        prob_rec = prob_all[inds[:, 0], inds[:, 1]]

        loss = nn.BCELoss()(prob_rec, torch.ones_like(answers, device=device).float())

        return loss
