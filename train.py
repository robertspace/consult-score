"""
Train PhoBERT Agent Quality Scorer trên local GPU (RTX 3050 6GB).

Khác notebook:
- BATCH_SIZE = 16 (tránh OOM trên 6GB VRAM)
- gradient_accumulation_steps = 2 (effective batch 32)
- Save checkpoints + history + metrics tự động
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

# === Config ===
DATA_DIR = Path(__file__).resolve().parent / 'data'
DATA_CSV = DATA_DIR / 'data_augmented.csv'
MODEL_DIR = Path(__file__).resolve().parent / 'model'
METRICS_PATH = Path(__file__).resolve().parent / 'metrics.json'
HISTORY_PATH = Path(__file__).resolve().parent / 'training_history.json'

MODEL_NAME = 'vinai/phobert-base'
MAX_LENGTH = 128
BATCH_SIZE = 16          # 6GB VRAM safe
GRAD_ACCUM_STEPS = 2     # Effective batch = 32
EPOCHS = 8
LEARNING_RATE = 2e-5
RANDOM_STATE = 42

SCORE_LABELS = {1: 'Kém', 2: 'Cần cải thiện', 3: 'Đạt', 4: 'Tốt', 5: 'Chuyên nghiệp'}


class AgentQualityDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=MAX_LENGTH):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx]) - 1
        enc = self.tokenizer(text, max_length=self.max_length, padding='max_length',
                             truncation=True, return_tensors='pt')
        return {
            'input_ids': enc['input_ids'].flatten(),
            'attention_mask': enc['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long),
        }


def train_epoch(model, loader, optimizer, scheduler, criterion, device, accum_steps):
    model.train()
    total_loss = 0
    preds_all, labels_all = [], []
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc='Training')):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)

        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        loss = criterion(outputs.logits, labels) / accum_steps
        loss.backward()
        total_loss += loss.item() * accum_steps

        if (step + 1) % accum_steps == 0 or (step + 1) == len(loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()

        preds = torch.argmax(outputs.logits, dim=1)
        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())

    return (
        total_loss / len(loader),
        accuracy_score(labels_all, preds_all),
        f1_score(labels_all, preds_all, average='weighted'),
        mean_absolute_error(labels_all, preds_all),
    )


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    preds_all, labels_all = [], []
    for batch in tqdm(loader, desc='Evaluating'):
        input_ids = batch['input_ids'].to(device)
        attention_mask = batch['attention_mask'].to(device)
        labels = batch['labels'].to(device)
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        preds = torch.argmax(outputs.logits, dim=1)
        preds_all.extend(preds.cpu().numpy())
        labels_all.extend(labels.cpu().numpy())
    return (
        accuracy_score(labels_all, preds_all),
        f1_score(labels_all, preds_all, average='weighted'),
        mean_absolute_error(labels_all, preds_all),
        preds_all, labels_all,
    )


def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')
    if device.type == 'cuda':
        print(f'  GPU: {torch.cuda.get_device_name(0)}')
        print(f'  VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')

    print(f'\nLoading {DATA_CSV.name}...')
    df = pd.read_csv(DATA_CSV)
    df = df[df['tin_nhan'].notna() & (df['tin_nhan'].str.strip() != '')]
    df = df[df['diem'].isin([1, 2, 3, 4, 5])]
    print(f'  Total: {len(df)}')
    print(f'  Distribution: {df["diem"].value_counts().sort_index().to_dict()}')

    train_df, temp_df = train_test_split(df, test_size=0.3, random_state=RANDOM_STATE, stratify=df['diem'])
    val_df, test_df = train_test_split(temp_df, test_size=0.5, random_state=RANDOM_STATE, stratify=temp_df['diem'])
    print(f'  Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}')

    print('\nLoading PhoBERT...')
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    id2label = {i: SCORE_LABELS[i + 1] for i in range(5)}
    label2id = {v: k for k, v in id2label.items()}
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL_NAME, num_labels=5, id2label=id2label, label2id=label2id,
    ).to(device)

    train_ds = AgentQualityDataset(train_df['tin_nhan'].values, train_df['diem'].values, tokenizer)
    val_ds = AgentQualityDataset(val_df['tin_nhan'].values, val_df['diem'].values, tokenizer)
    test_ds = AgentQualityDataset(test_df['tin_nhan'].values, test_df['diem'].values, tokenizer)

    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE, num_workers=0)
    print(f'  Train batches: {len(train_loader)} (batch_size={BATCH_SIZE}, accum={GRAD_ACCUM_STEPS}, effective={BATCH_SIZE*GRAD_ACCUM_STEPS})')

    class_weights = compute_class_weight('balanced', classes=np.array([0, 1, 2, 3, 4]),
                                          y=train_df['diem'].values - 1)
    print(f'  Class weights: {[f"{w:.3f}" for w in class_weights]}')
    criterion = nn.CrossEntropyLoss(weight=torch.tensor(class_weights, dtype=torch.float).to(device))

    optimizer = AdamW(model.parameters(), lr=LEARNING_RATE)
    total_steps = (len(train_loader) // GRAD_ACCUM_STEPS) * EPOCHS
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    print(f'\n{"="*80}\nStart training {EPOCHS} epochs\n{"="*80}')
    best_val_f1 = 0.0
    history = []

    for epoch in range(EPOCHS):
        print(f'\n--- Epoch {epoch + 1}/{EPOCHS} ---')
        train_loss, train_acc, train_f1, train_mae = train_epoch(
            model, train_loader, optimizer, scheduler, criterion, device, GRAD_ACCUM_STEPS)
        val_acc, val_f1, val_mae, _, _ = evaluate(model, val_loader, device)
        print(f'Train | loss={train_loss:.4f} acc={train_acc:.4f} f1={train_f1:.4f} mae={train_mae:.4f}')
        print(f'Val   | acc={val_acc:.4f} f1={val_f1:.4f} mae={val_mae:.4f}')

        history.append({
            'epoch': epoch + 1,
            'train_loss': train_loss, 'train_acc': train_acc, 'train_f1': train_f1, 'train_mae': train_mae,
            'val_acc': val_acc, 'val_f1': val_f1, 'val_mae': val_mae,
        })

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            print(f'✓ New best! Saving model...')
            model.save_pretrained(MODEL_DIR)
            tokenizer.save_pretrained(MODEL_DIR)

        with open(HISTORY_PATH, 'w', encoding='utf-8') as f:
            json.dump(history, f, ensure_ascii=False, indent=2)

    # Final test eval
    print(f'\n{"="*80}\nFinal Test Eval (loading best checkpoint)\n{"="*80}')
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_DIR).to(device)
    test_acc, test_f1, test_mae, test_preds, test_labels = evaluate(model, test_loader, device)

    test_preds_5 = [p + 1 for p in test_preds]
    test_labels_5 = [l + 1 for l in test_labels]
    off_by_one = np.mean(np.abs(np.array(test_preds_5) - np.array(test_labels_5)) <= 1)

    print(f'\nAccuracy:        {test_acc:.4f}')
    print(f'F1 (weighted):   {test_f1:.4f}')
    print(f'MAE:             {test_mae:.4f}')
    print(f'Within ±1 score: {off_by_one:.4f}')

    target_names = [f'{s} - {SCORE_LABELS[s]}' for s in range(1, 6)]
    print('\n' + classification_report(test_labels_5, test_preds_5, target_names=target_names))
    cm = confusion_matrix(test_labels_5, test_preds_5)
    print('Confusion Matrix:')
    print('       Predicted\n       1    2    3    4    5')
    for i, row in enumerate(cm):
        print(f'True {i+1}  {row[0]:>4} {row[1]:>4} {row[2]:>4} {row[3]:>4} {row[4]:>4}')

    # Save metrics
    metrics = {
        'test_accuracy': float(test_acc), 'test_f1_weighted': float(test_f1),
        'test_mae': float(test_mae), 'within_plus_minus_1': float(off_by_one),
        'confusion_matrix': cm.tolist(),
        'classification_report': classification_report(test_labels_5, test_preds_5, target_names=target_names, output_dict=True),
        'config': {
            'model_name': MODEL_NAME, 'max_length': MAX_LENGTH, 'batch_size': BATCH_SIZE,
            'grad_accum_steps': GRAD_ACCUM_STEPS, 'effective_batch': BATCH_SIZE * GRAD_ACCUM_STEPS,
            'epochs': EPOCHS, 'learning_rate': LEARNING_RATE,
        },
    }
    with open(METRICS_PATH, 'w', encoding='utf-8') as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f'\n✓ Saved metrics: {METRICS_PATH}')
    print(f'✓ Saved model: {MODEL_DIR}')
    print(f'\nDone. Best Val F1: {best_val_f1:.4f}')


if __name__ == '__main__':
    main()
