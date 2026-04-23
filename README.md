# HeadHunter Employer Reviews Moderator

> Automatic content moderation system for HH.ru employer reviews using Multi-label BERT — classifying rejection reasons across 8 categories with domain-adaptive MLM pretraining.

---

## Overview

This project automates content moderation for HeadHunter (HH.ru), Russia's largest job platform. The model analyzes employee and applicant reviews of employers and predicts **which of 8 moderation rejection rules are violated** — or confirms that the review passes moderation (class 0).

The task is framed as **multi-label classification**: a single review can simultaneously violate multiple rules (e.g. profanity + no useful information), requiring 9 independent binary predictions per sample.

---

## Problem Setup

| | |
|---|---|
| **Input** | Review text: `[CLS] positive_part [SEP] negative_part [SEP]` |
| **Output** | 9-dim binary vector — class 0 (approved) + classes 1–8 (rejection reasons) |
| **Approach** | Binary Relevance: each label gets its own sigmoid classifier |
| **Loss** | `BCEWithLogitsLoss` |
| **Metric** | Sample-averaged F1-score |

$$F_1 = \frac{1}{n}\sum_{i=1}^n 2\frac{precision_i \cdot recall_i}{precision_i + recall_i}$$

---

## Model Architecture

```
rubert-tiny2  (cointegrated/rubert-tiny2)
    └── AutoModel encoder
    └── CLS token embedding  →  hidden_size
    └── Dropout(0.1)
    └── Linear(hidden_size → 9)   # multi-label classifier head
```

**Input format:** positive and negative review parts are concatenated with `[SEP]` and fed as a single sequence — the CLS token aggregates both halves for classification.

**Russian BERT models evaluated:**
- `cointegrated/rubert-tiny2` ← selected (lightweight, fast inference)
- `ai-forever/ruBert-base`
- `DeepPavlov/rubert-base-cased`
- `DeepPavlov/distilrubert-base-cased-conversational`
- `ai-forever/ruRoberta-large`

---

## Training Strategy

Three training regimes are compared:

| Regime | Backbone | Classifier head | LR |
|---|---|---|---|
| **Frozen** | ❄️ Frozen | Trained | 2e-4 |
| **Full fine-tune** | 🔥 Trainable | Trained | 2e-5 |
| **MLM pretrain → fine-tune** | Domain-adapted → 🔥 | Trained | 2e-4 |

**MLM Domain Adaptation:**
Before classification fine-tuning, `rubert-tiny2` is additionally pretrained on the HH.ru review corpus using Masked Language Modeling (`run_mlm.py`). This adapts the model to the specific vocabulary and style of employer reviews, improving downstream F1.

---

## Stack

```
Python                  3.x
PyTorch                 torch, torch.nn
HuggingFace             transformers, datasets
Model                   cointegrated/rubert-tiny2
Tokenizer               AutoTokenizer (max_length=512, dynamic padding via DataCollatorWithPadding)
Optimizer               AdamW
Metrics                 custom sample-averaged F1, sklearn.metrics.f1_score
pandas / numpy          data processing
seaborn / matplotlib    visualization
Platform                Google Colab (CUDA)
```

---

## Pipeline

```
1. Load raw CSV data (positive, negative review text + target labels)
2. Parse multi-label targets → MultiLabelBinarizer → 9-dim binary vectors
3. Tokenize: [CLS] positive [SEP] negative [SEP], truncate to 512 tokens
4. Build HuggingFace Dataset objects + DataCollatorWithPadding
5. Train frozen model (classifier head only, 30 epochs)
6. Train full model (all layers, 30 epochs)
7. MLM domain pretraining on review corpus → fine-tune full model
8. Evaluate all three regimes on validation set, compare F1
```

---

## How to Run

**1. Install dependencies**
```bash
pip install torch transformers datasets scikit-learn pandas numpy \
            seaborn matplotlib tqdm
```

**2. Run the notebook**
```bash
jupyter notebook HeadHunter_Employer_Reviews_Moderator.ipynb
```

**3. MLM pretraining (optional, improves F1)**
```bash
python run_mlm.py \
  --model_name_or_path cointegrated/rubert-tiny2 \
  --train_file train_dataset.csv \
  --do_train --do_eval \
  --output_dir ./bert-finetuned \
  --num_train_epochs 1 \
  --per_device_train_batch_size 8 \
  --max_seq_length 128 \
  --line_by_line
```

---

## Project Structure

```
.
├── HeadHunter_Employer_Reviews_Moderator.ipynb
├── run_mlm.py                  # HuggingFace MLM pretraining script
├── train_dataset.csv           # exported review texts for MLM
├── bert-finetuned/             # MLM-pretrained checkpoint
└── README.md
```

---

*Author: Anastasia Alexandrova · MIPT · 2025*
