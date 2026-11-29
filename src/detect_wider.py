"""Roda um detector em todo o WIDER FACE (validação) e grava as predições no formato oficial:
    preds/<detector>/<evento>/<imagem>.txt  ->  nome, nº de caixas, linhas "x y w h score"
Retomável: imagens já processadas são puladas. Tempo por imagem vai para preds/<detector>_times.csv.

Uso: python src/detect_wider.py haar|mtcnn [--limit N]
"""
import argparse
import csv
import time
from pathlib import Path

import cv2

from detectors import build_detector

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / 'data' / 'wider' / 'WIDER_val' / 'images'
PREDS = ROOT / 'outputs' / 'wider_preds'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('detector', choices=['haar', 'mtcnn', 'mtcnn_artigo'])
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--max-new', type=int, default=None,
                        help='processa no máximo N imagens novas e sai (o TF acumula memória por formato de entrada)')
    args = parser.parse_args()

    detector = build_detector(args.detector)
    out_dir = PREDS / args.detector
    out_dir.mkdir(parents=True, exist_ok=True)
    times_path = PREDS / f'{args.detector}_times.csv'
    new_file = not times_path.exists()
    images = sorted(IMAGES.glob('*/*.jpg'))[: args.limit]
    with open(times_path, 'a', newline='') as tf:
        writer = csv.writer(tf)
        if new_file:
            writer.writerow(['image', 'height', 'width', 'n_detections', 'seconds'])
        for i, path in enumerate(images):
            target = out_dir / path.parent.name / (path.stem + '.txt')
            if target.exists():
                continue
            if args.max_new is not None:
                if args.max_new <= 0:
                    break
                args.max_new -= 1
            image = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
            start = time.perf_counter()
            faces = detector(image)
            seconds = time.perf_counter() - start
            target.parent.mkdir(parents=True, exist_ok=True)
            lines = [path.stem, str(len(faces))]
            lines += [f"{f['box'][0]} {f['box'][1]} {f['box'][2]} {f['box'][3]} {f['score']:.6f}" for f in faces]
            tmp = target.with_suffix('.tmp')
            tmp.write_text('\n'.join(lines) + '\n')
            tmp.rename(target)
            writer.writerow([f'{path.parent.name}/{path.name}', *image.shape[:2], len(faces), f'{seconds:.4f}'])
            tf.flush()
            if i % 100 == 0:
                print(f'{args.detector}: {i}/{len(images)} ({seconds:.2f}s/img)', flush=True)
    print('fim', flush=True)


if __name__ == '__main__':
    main()
