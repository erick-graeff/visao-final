"""Sorteia uma amostra balanceada do ExpW e baixa só as imagens originais necessárias (arquivo por arquivo, via kagglehub).

ExpW completo tem 8,1 GB; a amostra fica em ~100 MB. Formato de label.lst (readme oficial):
    imagem  id_rosto  top  left  right  bottom  confiança  expressão
Expressões: 0 angry, 1 disgust, 2 fear, 3 happy, 4 sad, 5 surprise, 6 neutral.

Uso: python src/sample_expw.py [--per-class 400] [--min-conf 60] [--workers 4]
"""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import kagglehub
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
HANDLE = 'mohammedaaltaha/expwds'
EXPW_TO_CLASS = {0: 'anger', 1: 'disgust', 2: 'fear', 3: 'happiness', 4: 'sadness', 5: 'surprise', 6: 'neutral'}
SEED = 42


def load_labels():
    path = kagglehub.dataset_download(HANDLE, path='label/label.lst')
    cols = ['image', 'face_id', 'top', 'left', 'right', 'bottom', 'confidence', 'expression']
    frame = pd.read_csv(path, sep=' ', header=None, names=cols)
    frame['label'] = frame.expression.map(EXPW_TO_CLASS)
    # Caixa em x, y, w, h (pixels da imagem original).
    frame['x'], frame['y'] = frame.left, frame.top
    frame['w'], frame['h'] = frame.right - frame.left, frame.bottom - frame.top
    return frame


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--per-class', type=int, default=400)
    parser.add_argument('--min-conf', type=float, default=60)
    parser.add_argument('--workers', type=int, default=4)
    args = parser.parse_args()

    frame = load_labels()
    pool = frame[frame.confidence >= args.min_conf]
    sample = pd.concat([g.sample(min(len(g), args.per_class), random_state=SEED)
                        for _, g in pool.groupby('label')], ignore_index=True)
    # Rostos que dividem a imagem com outros rostos anotados (para saber se o detector achou o rosto certo).
    sample['faces_in_image'] = sample.image.map(frame.image.value_counts())
    print(sample.label.value_counts().to_string(), f'\ntotal {len(sample)} rostos, {sample.image.nunique()} imagens', flush=True)

    def fetch(name):
        return name, kagglehub.dataset_download(HANDLE, path=f'origin/{name}')

    paths, failed = {}, []
    names = sorted(sample.image.unique())
    with ThreadPoolExecutor(args.workers) as ex:
        futures = {ex.submit(fetch, n): n for n in names}
        for i, fut in enumerate(as_completed(futures)):
            try:
                name, path = fut.result()
                paths[name] = path
            except Exception as err:  # noqa: BLE001 — registra e segue; a imagem fica de fora da amostra
                failed.append((futures[fut], repr(err)))
            if i % 200 == 0:
                print(f'download {i}/{len(names)}', flush=True)
    sample['path'] = sample.image.map(paths)
    out = ROOT / 'outputs' / 'expw_sample.csv'
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.dropna(subset=['path']).to_csv(out, index=False)
    print(f'{len(paths)} imagens baixadas, {len(failed)} falhas -> {out}', flush=True)
    for name, err in failed[:20]:
        print('falha', name, err)


if __name__ == '__main__':
    main()
