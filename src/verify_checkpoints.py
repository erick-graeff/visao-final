"""Reavalia os checkpoints de models/ na validação (10% do treino, semente 42): o F1 tem que bater com o do treino.

Saída: outputs/checkpoint_check.csv.
"""
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from fer_models import CHECKPOINTS, CLASS_TO_ID, load_model, load_val_split, predict

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for dataset, ckpt in CHECKPOINTS.items():
        val = load_val_split(dataset)
        images = [Image.open(p).copy() for p in val.image]
        y = val.label.map(CLASS_TO_ID).to_numpy()
        pred, _ = predict(load_model(ckpt), images)
        rows.append({'dataset': dataset, 'checkpoint': ckpt.name, 'n_val': len(val),
                     'val_acc': accuracy_score(y, pred), 'val_f1_macro': f1_score(y, pred, average='macro')})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(ROOT / 'outputs' / 'checkpoint_check.csv', index=False)


if __name__ == '__main__':
    main()
