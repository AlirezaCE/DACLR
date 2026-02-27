# DACLR with Hard Negative Mining

This project extends the TACLR (Text Augmentation Contrastive Learning Representation) model by implementing a **Hard Negative Mining** strategy for improved contrastive learning.

## Base Project

This work is based on [TACLR](https://gitlab.com/models-for-paper/taclr).

## Novelty: Hard Negative Mining

Instead of treating all other samples in a batch as equally important negative samples, our approach identifies and prioritizes samples that are:
- Semantically close to the anchor (high similarity)
- But belong to a different class (true negatives)

These "hard negatives" force the model to learn more discriminative representations.

### Modified Loss Function

$$\mathcal{L} = -\log \frac{\exp(\text{sim}(z_i, z_i^{+}) / \tau)}{\exp(\text{sim}(z_i, z_i^{+}) / \tau) + \sum_{j \in N_{hard}} \exp(\text{sim}(z_i, z_j) / \tau)}$$

Where:
- $z_i$ is the anchor embedding
- $z_i^{+}$ is the positive (augmented) sample embedding
- $N_{hard}$ are the top-K hard negative samples
- $\tau$ is the temperature parameter

## New Files

- `CLR/hard_negative_loss.py` - Hard Negative Mining loss implementations
- `daclr_hard_neg.py` - Modified DaCLR model with hard negative support
- `run_hard_negative.py` - Comparison script for experiments

## Installation

```bash
pip install -r requirements.txt
python -c "import nltk; nltk.download('wordnet')"
```

## Data Preparation

1. Download the subjectivity dataset from [Cornell Movie Review Data](https://www.cs.cornell.edu/people/pabo/movie-review-data/)
2. Place files in `data/subj/` as `subj.subjective` and `subj.objective`
3. Download [GloVe embeddings](https://nlp.stanford.edu/projects/glove/) (840B.300d) to project root
4. Run preprocessing:
```bash
cd dataset && python subj_process.py
```

## Usage

### Run Comparison Experiments

```bash
python run_hard_negative.py
```

This runs three experiments:
1. Baseline TACLR (standard NT-Xent loss)
2. TACLR + Hard Negative Mining (hybrid)
3. TACLR + Pure Hard Negative Mining

### Configuration

In `run_hard_negative.py`, you can adjust:
- `top_k_hard`: Number of hard negatives to select (default: 5)
- `hard_negative_weight`: Weight for hard negative loss (default: 0.5)
- `pure_hard_negative`: Use only hard negatives (default: False)

## Results

| Method | Test Accuracy |
|--------|---------------|
| Baseline (NT-Xent) | - |
| Hard Negative Mining | - |
| Pure Hard Negative | - |

## Citation

If you use this code, please cite the original TACLR work.

## License

See the original [TACLR repository](https://gitlab.com/models-for-paper/taclr) for license information.