"""Fine-tuning da ResNet-18 (ImageNet) para as 7 expressões, no RAF-DB ou no FER2013.

Receita: 112 px, batch 32, AdamW, cosine annealing, label smoothing 0,1, até 20 épocas com early stopping
(paciência 5) sobre o F1 macro da validação; o checkpoint salvo é o da melhor época. Learning rate e weight
decay de cada dataset foram escolhidos numa busca em grade pelo F1 de validação (HPARAMS).
Augmentation: flip horizontal, rotação de ±10°, recorte aleatório (90–100% da área) e brilho ±15%.

Uso: python src/train_classifier.py rafdb|fer2013 [--out models]
Saída: <out>/<dataset>_resnet18.pt, <out>/<dataset>_history.csv e <out>/<dataset>_config.json.
Tempo numa GTX 1060 3GB: ~7 min (RAF-DB) e ~16 min (FER2013).
"""
import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset

from fer_models import (CLASS_TO_ID, CLASSES, DEVICE, EVAL_TRANSFORM, IMAGE_SIZE, MODELS, SEED, TRAIN_TRANSFORM,
                        build_model, load_train_val)

BASE = dict(image_size=IMAGE_SIZE, batch_size=32, epochs=20, patience=5, label_smoothing=0.1, seed=SEED)
HPARAMS = {
    'rafdb': dict(learning_rate=3e-4, weight_decay=1e-4),
    'fer2013': dict(learning_rate=3e-3, weight_decay=1e-3),
}


class ExpressionDataset(Dataset):
    def __init__(self, frame, transform):
        self.frame = frame.reset_index(drop=True)
        self.transform = transform

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, index):
        row = self.frame.iloc[index]
        with Image.open(row.image) as opened:
            image = opened.convert('RGB')
        return self.transform(image), CLASS_TO_ID[row.label]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate(model, loader, criterion):
    model.eval()
    targets, preds, total_loss = [], [], 0.0
    for images, y in loader:
        images, y = images.to(DEVICE), y.to(DEVICE)
        logits = model(images)
        total_loss += criterion(logits, y).item() * y.size(0)
        targets += y.cpu().tolist()
        preds += logits.argmax(1).cpu().tolist()
    return {'loss': total_loss / len(targets), 'accuracy': accuracy_score(targets, preds),
            'f1_macro': f1_score(targets, preds, labels=range(len(CLASSES)), average='macro', zero_division=0)}


def train(dataset, out_dir, workers=2):
    cfg = {'dataset': dataset, 'model': 'resnet18', **BASE, **HPARAMS[dataset]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f'{dataset}_config.json').write_text(json.dumps(cfg, indent=1))
    set_seed(cfg['seed'])
    train_frame, val_frame = load_train_val(dataset)
    print(f'{dataset}: {len(train_frame)} treino, {len(val_frame)} validação; dispositivo {DEVICE}', flush=True)
    loaders = {
        'train': DataLoader(ExpressionDataset(train_frame, TRAIN_TRANSFORM), batch_size=cfg['batch_size'],
                            shuffle=True, num_workers=workers),
        'val': DataLoader(ExpressionDataset(val_frame, EVAL_TRANSFORM), batch_size=cfg['batch_size'],
                          shuffle=False, num_workers=workers),
    }
    model = build_model(pretrained=True).to(DEVICE)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg['label_smoothing'])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg['epochs'])
    checkpoint = out_dir / f'{dataset}_resnet18.pt'
    best_f1, best_epoch, stale, history = -1.0, 0, 0, []
    started = time.time()
    for epoch in range(1, cfg['epochs'] + 1):
        model.train()
        running, seen = 0.0, 0
        for images, y in loaders['train']:
            images, y = images.to(DEVICE), y.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images), y)
            loss.backward()
            optimizer.step()
            running += loss.item() * y.size(0)
            seen += y.size(0)
        scheduler.step()
        val = evaluate(model, loaders['val'], criterion)
        history.append({'epoch': epoch, 'train_loss': running / seen, **val})
        print(f"{epoch:02d}/{cfg['epochs']} train_loss={running / seen:.4f} val_loss={val['loss']:.4f} "
              f"val_acc={val['accuracy']:.4f} val_f1={val['f1_macro']:.4f}", flush=True)
        if val['f1_macro'] > best_f1:
            best_f1, best_epoch, stale = val['f1_macro'], epoch, 0
            torch.save(model.state_dict(), checkpoint)
        else:
            stale += 1
            if stale >= cfg['patience']:
                print(f"early stopping: F1 de validação sem melhora por {cfg['patience']} épocas", flush=True)
                break
    pd.DataFrame(history).to_csv(out_dir / f'{dataset}_history.csv', index=False)
    print(f'{dataset}: melhor época {best_epoch}, F1 macro de validação {best_f1:.4f} '
          f'({(time.time() - started) / 60:.1f} min) -> {checkpoint}', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('datasets', nargs='+', choices=list(HPARAMS))
    parser.add_argument('--out', type=Path, default=MODELS)
    parser.add_argument('--workers', type=int, default=2, help='processos de leitura de imagens')
    args = parser.parse_args()
    for dataset in args.datasets:
        train(dataset, args.out, args.workers)


if __name__ == '__main__':
    main()
