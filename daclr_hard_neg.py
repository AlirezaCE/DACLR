import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from CLR.clr_loss import NTXentLoss
from CLR.hard_negative_loss import HardNegativeNTXentLoss, PureHardNegativeLoss
from MIXUP.mix_loss import MixCoLoss


class DaCLR_HardNeg(nn.Module):
    """
    DaCLR with Hard Negative Mining.

    This model extends the original DaCLR by incorporating hard negative mining
    into the contrastive learning process. Hard negatives are samples that are
    semantically close to the anchor but belong to a different class.
    """
    def __init__(self, args, use_hard_negative=True, top_k_hard=5, hard_negative_weight=0.5, pure_hard_negative=False):
        super(DaCLR_HardNeg, self).__init__()

        self.model = args.base_model
        self.use_hard_negative = use_hard_negative
        self.pure_hard_negative = pure_hard_negative

        # Choose loss function based on configuration
        if use_hard_negative:
            if pure_hard_negative:
                self.nt_xent_criterion = PureHardNegativeLoss(args, top_k_hard=top_k_hard)
            else:
                self.nt_xent_criterion = HardNegativeNTXentLoss(
                    args, top_k_hard=top_k_hard, hard_negative_weight=hard_negative_weight
                )
        else:
            self.nt_xent_criterion = NTXentLoss(args)

        self.mix_lambda_alpha = args.mix_lambda_alpha
        self.mixco_criterion = MixCoLoss(args)
        self.mixco_loss_weight_gamma = args.mixco_loss_weight_gamma

    def forward(self, x1, x2, labels=None):
        """
        Args:
            x1: first augmented view (batch_size, seq_len)
            x2: second augmented view (batch_size, seq_len)
            labels: class labels for hard negative mining (batch_size,)
        """
        mix_lambda = None
        if self.mix_lambda_alpha > 0:
            mix_lambda = np.random.beta(
                self.mix_lambda_alpha, self.mix_lambda_alpha, x1.shape[0])
            mix_lambda = torch.from_numpy(
                mix_lambda).unsqueeze(1).to(x1.device).float()

        # Get representations and projections
        if self.mix_lambda_alpha > 0:
            _, z1, mix_z1, mixed_z1 = self.model(x1, mix_lambda)
            _, z2, mix_z2, mixed_z2 = self.model(x2, mix_lambda)
        else:
            _, z1 = self.model(x1)
            _, z2 = self.model(x2)

        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Compute contrastive loss with or without hard negatives
        if self.use_hard_negative and labels is not None:
            if self.pure_hard_negative:
                loss_clr = self.nt_xent_criterion(z1, z2, labels)
            else:
                loss_clr = self.nt_xent_criterion(z1, z2, labels)
        else:
            loss_clr = self.nt_xent_criterion(z1, z2)

        # Add MixCo loss if enabled
        if self.mix_lambda_alpha > 0:
            loss_mixco_z1 = self.mixco_criterion(z1, mix_z1, mixed_z1, mix_lambda)
            loss_mixco_z2 = self.mixco_criterion(z2, mix_z2, mixed_z2, mix_lambda)
            loss_mixco = 0.5 * loss_mixco_z1 + 0.5 * loss_mixco_z2
            return self.mixco_loss_weight_gamma * loss_mixco + (1 - self.mixco_loss_weight_gamma) * loss_clr
        else:
            return loss_clr