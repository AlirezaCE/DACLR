"""
TACLR with Hard Negative Mining - Comparison Script

This script trains and evaluates both the original TACLR and the
Hard Negative Mining variant to demonstrate the improvement.
"""
from models.textcnn import *
from models.textrnn import *
from models.textBert import *
from config import *
import pickle
import numpy as np
import torch
import os
from data_process import *
from torch.utils.data import DataLoader
from all_dataset import au_dataset, au_dataset_bert
from daclr import DaCLR
from daclr_hard_neg import DaCLR_HardNeg
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from models.MLP_CLS import clsModel
import torch.nn as nn


if torch.cuda.is_available():
    device = 'cuda:0'
else:
    device = 'cpu'
device = torch.device(device)


class nnCfg():
    def __init__(self, word2vec_len, class_num, sentence_length, word2vec_weight, projection_out_dim, pretrain=True):
        self.embed_dim = word2vec_len
        self.class_num = class_num
        self.sentence_length = sentence_length
        self.word2vec_weight = torch.tensor(np.array(word2vec_weight)).float().to(device)
        self.projection_out_dim = projection_out_dim
        self.pretrain = pretrain


class daclrCfg():
    def __init__(self, base_model, batch_size, device, projection_out_dim, temperature=0.5, use_cosine_similarity=True, mixco_loss_weight_gamma=0.5, mix_lambda_alpha=0.2):
        self.base_model = base_model
        self.batch_size = batch_size
        self.device = device
        self.temperature = temperature
        self.use_cosine_similarity = use_cosine_similarity
        self.projection_out_dim = projection_out_dim
        self.mixco_loss_weight_gamma = mixco_loss_weight_gamma
        self.mix_lambda_alpha = mix_lambda_alpha


class clsmodelCfg():
    def __init__(self, projection_out_dim, class_num):
        self.projection_out_dim = projection_out_dim
        self.class_num = class_num


class datasetCfg():
    def __init__(self, train_txt, word2id, id2word, device, input_size, num_classes, alpha_sr, alpha_ri, alpha_rs, alpha_rd, num_aug=3, percent_dataset=1.0):
        self.train_txt = train_txt
        self.word2id = word2id
        self.id2word = id2word
        self.device = device
        self.input_size = input_size
        self.num_classes = num_classes
        self.alpha_sr = alpha_sr
        self.alpha_ri = alpha_ri
        self.alpha_rs = alpha_rs
        self.alpha_rd = alpha_rd
        self.num_aug = num_aug
        self.percent_dataset = percent_dataset


def train_model(use_hard_negative=False, top_k_hard=5, hard_negative_weight=0.5, pure_hard_negative=False):
    """
    Train TACLR model with or without Hard Negative Mining.

    Args:
        use_hard_negative: Whether to use hard negative mining
        top_k_hard: Number of hard negatives to select
        hard_negative_weight: Weight for hard negative loss (0-1)
        pure_hard_negative: Use only hard negatives (no random negatives)
    """
    # Configuration
    BATCH_SIZE = 512
    EPOCH = 10
    LR = 1e-3
    WEIGHT_DECAY = 10e-5

    # Dataset settings
    datasets = ['cr', 'sst', 'subj', 'trec', 'mr']
    input_size_list = [40, 40, 40, 25, 30]
    num_classes_list = [2, 2, 2, 6, 2]
    alphas = [0.2, 0.2, 0.2, 0.2]

    set_id = 2  # subj dataset
    projection_out_dim = 128
    mix_lambda_alpha = 0.0  # Disable mixup for cleaner comparison

    # Model name for saving
    model_suffix = "hard_neg" if use_hard_negative else "baseline"
    if use_hard_negative and pure_hard_negative:
        model_suffix = "pure_hard_neg"

    print(f"\n{'='*60}")
    print(f"Training TACLR with {'Hard Negative Mining' if use_hard_negative else 'Standard NT-Xent Loss'}")
    if use_hard_negative:
        print(f"  - Top-K Hard Negatives: {top_k_hard}")
        print(f"  - Hard Negative Weight: {hard_negative_weight}")
        print(f"  - Pure Hard Negative: {pure_hard_negative}")
    print(f"{'='*60}\n")

    # Load word embeddings
    word2vec_weight_path = f'data/{datasets[set_id]}/train_{datasets[set_id]}_word2vec.pkl'
    word2id, id2word, word2vec_weight = get_dict_and_weight(word2vec_weight_path, 300)

    # Create dataset
    train_txt = f'data/{datasets[set_id]}/train_orig.txt'
    dataset_args = datasetCfg(
        train_txt, word2id, id2word, device,
        input_size_list[set_id], num_classes_list[set_id],
        alphas[0], alphas[1], alphas[2], alphas[3],
        num_aug=1, percent_dataset=1.0
    )
    dt = au_dataset(dataset_args)
    dl = DataLoader(dt, batch_size=BATCH_SIZE, shuffle=True, drop_last=True)

    # Create model
    nn_args = nnCfg(300, num_classes_list[set_id], input_size_list[set_id], word2vec_weight, projection_out_dim)
    base_model = textCNN(nn_args)
    base_model.to(device)

    daclr_args = daclrCfg(
        base_model, BATCH_SIZE, device, projection_out_dim,
        temperature=0.5, use_cosine_similarity=True,
        mixco_loss_weight_gamma=0.0, mix_lambda_alpha=mix_lambda_alpha
    )

    if use_hard_negative:
        model = DaCLR_HardNeg(
            daclr_args,
            use_hard_negative=True,
            top_k_hard=top_k_hard,
            hard_negative_weight=hard_negative_weight,
            pure_hard_negative=pure_hard_negative
        )
    else:
        model = DaCLR(daclr_args)

    model.to(device)

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Optimizer
    optimizer = Adam(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Training loop
    model.train()
    losses = []

    for epoch in range(EPOCH):
        epoch_loss = 0.0
        for i, data in enumerate(dl):
            optimizer.zero_grad()

            # data[0]: original, data[1]: aug1, data[2]: aug2, data[3]: labels
            if use_hard_negative:
                loss = model(data[1], data[2], labels=data[3])
            else:
                loss = model(data[1], data[2])

            loss.backward()
            optimizer.step()

            epoch_loss += loss.item()

            if i % 5 == 0:
                print(f"Epoch {epoch}/{EPOCH} | Batch {i}/{len(dl)} | Loss: {loss.item():.4f}")

        avg_loss = epoch_loss / len(dl)
        losses.append(avg_loss)
        print(f"Epoch {epoch} Average Loss: {avg_loss:.4f}")

    # Save model
    save_path = f'log/model/{datasets[set_id]}/CLR_cnn_{model_suffix}.dit'
    torch.save({'model': model.state_dict()}, save_path)
    print(f"Model saved to {save_path}")

    return model, base_model, losses


def evaluate_model(base_model, model_path, model_suffix):
    """Evaluate the trained model on classification task."""

    # Configuration
    BATCH_SIZE = 512
    EPOCH = 10
    LR = 1e-3
    WEIGHT_DECAY = 10e-5

    datasets = ['cr', 'sst', 'subj', 'trec', 'mr']
    input_size_list = [40, 40, 40, 25, 30]
    num_classes_list = [2, 2, 2, 6, 2]
    alphas = [0.2, 0.2, 0.2, 0.2]
    set_id = 2
    projection_out_dim = 128

    print(f"\n{'='*60}")
    print(f"Training Classifier on {model_suffix} representations")
    print(f"{'='*60}\n")

    # Load word embeddings
    word2vec_weight_path = f'data/{datasets[set_id]}/train_{datasets[set_id]}_word2vec.pkl'
    word2id, id2word, word2vec_weight = get_dict_and_weight(word2vec_weight_path, 300)

    # Create dataset
    train_txt = f'data/{datasets[set_id]}/train_orig.txt'
    dataset_args = datasetCfg(
        train_txt, word2id, id2word, device,
        input_size_list[set_id], num_classes_list[set_id],
        alphas[0], alphas[1], alphas[2], alphas[3],
        num_aug=1, percent_dataset=1.0
    )
    dt = au_dataset(dataset_args)
    dl = DataLoader(dt, batch_size=BATCH_SIZE, shuffle=True, drop_last=False)

    # Create classifier
    clsModel_args = clsmodelCfg(projection_out_dim, num_classes_list[set_id])
    cls_model = clsModel(clsModel_args)
    cls_model.to(device)

    # Freeze base model, train only classifier
    for param in base_model.parameters():
        param.requires_grad = False

    optimizer = Adam(cls_model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)

    # Train classifier
    base_model.eval()
    cls_model.train()

    for epoch in range(EPOCH):
        for i, data in enumerate(dl):
            optimizer.zero_grad()

            with torch.no_grad():
                h, _ = base_model(data[0])

            loss, _ = cls_model(h, data[3])
            loss.backward()
            optimizer.step()

            if i % 5 == 0:
                print(f"Epoch {epoch}/{EPOCH} | Batch {i}/{len(dl)} | Loss: {loss.item():.4f}")

    # Evaluate on test set
    test_txt = f'data/{datasets[set_id]}/test.txt'
    test_dataset_args = datasetCfg(
        test_txt, word2id, id2word, device,
        input_size_list[set_id], num_classes_list[set_id],
        alphas[0], alphas[1], alphas[2], alphas[3],
        num_aug=1, percent_dataset=1.0
    )
    test_dt = au_dataset(test_dataset_args)
    test_dl = DataLoader(test_dt, batch_size=1, shuffle=False, drop_last=False)

    cls_model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for data in test_dl:
            h, _ = base_model(data[0])
            _, logits = cls_model(h, data[3])
            _, predicted = torch.max(logits, 1)
            total += data[3].size(0)
            correct += (predicted == data[3]).sum().item()

    accuracy = correct / total
    print(f"\n{'='*60}")
    print(f"Test Accuracy ({model_suffix}): {accuracy:.4f} ({correct}/{total})")
    print(f"{'='*60}\n")

    return accuracy


if __name__ == "__main__":
    results = {}

    # 1. Train and evaluate baseline (standard NT-Xent)
    print("\n" + "="*80)
    print("EXPERIMENT 1: Baseline TACLR (Standard NT-Xent Loss)")
    print("="*80)
    _, base_model_baseline, losses_baseline = train_model(use_hard_negative=False)
    acc_baseline = evaluate_model(base_model_baseline, None, "baseline")
    results['baseline'] = {'accuracy': acc_baseline, 'losses': losses_baseline}

    # 2. Train and evaluate with Hard Negative Mining (hybrid)
    print("\n" + "="*80)
    print("EXPERIMENT 2: TACLR with Hard Negative Mining (Hybrid)")
    print("="*80)
    _, base_model_hard, losses_hard = train_model(
        use_hard_negative=True,
        top_k_hard=5,
        hard_negative_weight=0.5
    )
    acc_hard = evaluate_model(base_model_hard, None, "hard_negative")
    results['hard_negative'] = {'accuracy': acc_hard, 'losses': losses_hard}

    # 3. Train and evaluate with Pure Hard Negative Mining
    print("\n" + "="*80)
    print("EXPERIMENT 3: TACLR with Pure Hard Negative Mining")
    print("="*80)
    _, base_model_pure, losses_pure = train_model(
        use_hard_negative=True,
        top_k_hard=10,
        pure_hard_negative=True
    )
    acc_pure = evaluate_model(base_model_pure, None, "pure_hard_negative")
    results['pure_hard_negative'] = {'accuracy': acc_pure, 'losses': losses_pure}

    # Print summary
    print("\n" + "="*80)
    print("FINAL RESULTS SUMMARY")
    print("="*80)
    print(f"{'Method':<30} {'Test Accuracy':<15}")
    print("-"*45)
    for method, data in results.items():
        print(f"{method:<30} {data['accuracy']:.4f}")

    # Calculate improvement
    if results['hard_negative']['accuracy'] > results['baseline']['accuracy']:
        improvement = (results['hard_negative']['accuracy'] - results['baseline']['accuracy']) * 100
        print(f"\nHard Negative Mining improvement: +{improvement:.2f}%")