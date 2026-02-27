import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class HardNegativeNTXentLoss(nn.Module):
    """
    NT-Xent Loss with Hard Negative Mining.

    Instead of treating all other samples as equally important negatives,
    this loss identifies and prioritizes samples that are semantically close
    to the anchor but belong to a different class (hard negatives).
    """
    def __init__(self, args, top_k_hard=5, hard_negative_weight=0.5):
        super(HardNegativeNTXentLoss, self).__init__()
        self.args = args
        self.batch_size = args.batch_size
        self.device = args.device
        self.temperature = args.temperature
        self.top_k_hard = top_k_hard
        self.hard_negative_weight = hard_negative_weight  # weight for combining hard and random negatives

        self.similarity_function = self._get_similarity_function(args.use_cosine_similarity)
        self.criterion = nn.CrossEntropyLoss()

    def _get_similarity_function(self, use_cosine_similarity):
        if use_cosine_similarity:
            return self._cosine_similarity
        else:
            return self._dot_similarity

    def _dot_similarity(self, x, y):
        v = torch.tensordot(x.unsqueeze(1), y.T.unsqueeze(0), dims=2)
        return v

    def _cosine_similarity(self, x, y):
        v = F.cosine_similarity(x.unsqueeze(1), y.unsqueeze(0), dim=-1)
        return v

    def _get_correlated_mask(self, batch_size):
        """Create mask to exclude self-similarity and positive pairs"""
        diag = np.eye(2 * batch_size)
        l1 = np.eye(2 * batch_size, 2 * batch_size, k=-batch_size)
        l2 = np.eye(2 * batch_size, 2 * batch_size, k=batch_size)
        mask = torch.from_numpy((diag + l1 + l2))
        mask = (1 - mask).bool()
        return mask.to(self.device)

    def forward(self, z1, z2, labels=None):
        """
        Args:
            z1: embeddings of original/augmented samples (batch_size, embed_dim)
            z2: embeddings of augmented samples (batch_size, embed_dim)
            labels: class labels for hard negative mining (batch_size,)
                    If None, falls back to standard NT-Xent loss
        """
        batch_size = z1.shape[0]

        # Concatenate representations: [z1_0, z1_1, ..., z2_0, z2_1, ...]
        representations = torch.cat([z1, z2], dim=0)  # (2*batch_size, embed_dim)

        # Compute similarity matrix
        similarity_matrix = self.similarity_function(representations, representations)

        # Get positive pairs (diagonal offset by batch_size)
        l_pos = torch.diag(similarity_matrix, batch_size)
        r_pos = torch.diag(similarity_matrix, -batch_size)
        positives = torch.cat([l_pos, r_pos]).view(2 * batch_size, 1)

        # Create mask to exclude self and positive pairs
        mask = self._get_correlated_mask(batch_size)

        if labels is not None and self.top_k_hard > 0:
            # === Hard Negative Mining ===
            # Duplicate labels for both z1 and z2
            labels_extended = torch.cat([labels, labels], dim=0)  # (2*batch_size,)

            # Create label mask: True where labels are different (potential negatives)
            label_mask = (labels_extended.view(-1, 1) != labels_extended.view(1, -1))

            # Combine with correlation mask (exclude self and positive pairs)
            negative_mask = mask & label_mask

            # Get similarities for potential hard negatives
            # Set non-negative positions to very low value
            hard_neg_similarities = similarity_matrix.clone()
            hard_neg_similarities[~negative_mask] = -1e9

            # Select top-k hardest negatives per sample
            k = min(self.top_k_hard, negative_mask.sum(dim=1).min().item())
            if k > 0:
                top_k_hard_neg, _ = torch.topk(hard_neg_similarities, k, dim=1)
            else:
                top_k_hard_neg = torch.zeros(2 * batch_size, 1).to(self.device)

            # Get random negatives (standard approach)
            random_negatives = similarity_matrix[mask].view(2 * batch_size, -1)

            # Combine: positives + hard negatives + random negatives
            # Weight hard negatives more heavily
            logits_hard = torch.cat([positives, top_k_hard_neg], dim=1) / self.temperature
            logits_random = torch.cat([positives, random_negatives], dim=1) / self.temperature

            # Labels: positive is always at index 0
            target = torch.zeros(2 * batch_size, dtype=torch.long, device=self.device)

            # Compute combined loss
            loss_hard = self.criterion(logits_hard, target)
            loss_random = self.criterion(logits_random, target)

            loss = self.hard_negative_weight * loss_hard + (1 - self.hard_negative_weight) * loss_random
        else:
            # Standard NT-Xent loss (no labels provided)
            negatives = similarity_matrix[mask].view(2 * batch_size, -1)
            logits = torch.cat([positives, negatives], dim=1) / self.temperature
            target = torch.zeros(2 * batch_size, dtype=torch.long, device=self.device)
            loss = self.criterion(logits, target)

        return loss


class PureHardNegativeLoss(nn.Module):
    """
    Contrastive loss using ONLY hard negatives.

    This is a more aggressive version that completely replaces random negatives
    with hard negatives selected based on class labels.

    Formula:
    L = -log( exp(sim(z_i, z_i+) / τ) / (exp(sim(z_i, z_i+) / τ) + Σ_{j∈N_hard} exp(sim(z_i, z_j) / τ)) )
    """
    def __init__(self, args, top_k_hard=10):
        super(PureHardNegativeLoss, self).__init__()
        self.device = args.device
        self.temperature = args.temperature
        self.top_k_hard = top_k_hard

    def forward(self, z1, z2, labels):
        """
        Args:
            z1: anchor embeddings (batch_size, embed_dim)
            z2: positive embeddings (batch_size, embed_dim)
            labels: class labels (batch_size,)
        """
        batch_size = z1.shape[0]

        # Normalize embeddings
        z1 = F.normalize(z1, dim=1)
        z2 = F.normalize(z2, dim=1)

        # Compute positive similarities (anchor with its augmented version)
        pos_sim = F.cosine_similarity(z1, z2, dim=1)  # (batch_size,)

        # Compute all pairwise similarities between anchors
        anchor_sim = torch.mm(z1, z1.t())  # (batch_size, batch_size)

        # Create mask for different classes (potential hard negatives)
        labels = labels.view(-1, 1)
        diff_class_mask = (labels != labels.t())  # True where classes differ

        # Mask out same-sample similarity
        self_mask = ~torch.eye(batch_size, dtype=torch.bool, device=self.device)
        negative_mask = diff_class_mask & self_mask

        # Set non-negative positions to very low value
        hard_neg_sim = anchor_sim.clone()
        hard_neg_sim[~negative_mask] = -1e9

        # Select top-k hardest negatives
        k = min(self.top_k_hard, negative_mask.sum(dim=1).min().item())
        if k == 0:
            # Fallback: use all negatives if no hard negatives available
            k = 1
            hard_neg_sim = anchor_sim.clone()
            hard_neg_sim[~self_mask] = -1e9

        top_k_hard_neg, _ = torch.topk(hard_neg_sim, k, dim=1)  # (batch_size, k)

        # Compute loss
        # Numerator: exp(sim(anchor, positive) / temperature)
        pos_exp = torch.exp(pos_sim / self.temperature)  # (batch_size,)

        # Denominator: positive + sum of hard negatives
        neg_exp = torch.exp(top_k_hard_neg / self.temperature).sum(dim=1)  # (batch_size,)

        # NCE loss
        loss = -torch.log(pos_exp / (pos_exp + neg_exp + 1e-8)).mean()

        return loss