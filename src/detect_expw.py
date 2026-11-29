"""Roda Haar e MTCNN (1) nas imagens originais da amostra do ExpW e (2) nos recortes de validação do
RAF-DB e do FER2013, que servem para estimar o template de alinhamento de cada classificador.

Saída (retomável, uma linha JSON por imagem): outputs/detections/<origem>_<detector>.jsonl

Uso: python src/detect_expw.py [expw|rafdb|fer2013 ...] [--detectors haar mtcnn]
"""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from detectors import build_detector
from fer_models import load_val_split

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs' / 'detections'
# Os recortes do RAF-DB (100 px) e do FER2013 (48 px) são pequenos demais para o MTCNN com min_face=20 achar
# o rosto com folga; ampliamos para 200 px antes de detectar (as coordenadas voltam à escala original).
CROP_UPSCALE = 200


def image_list(source):
    if source == 'expw':
        sample = pd.read_csv(ROOT / 'outputs' / 'expw_sample.csv')
        return sorted(sample.path.unique())
    return list(load_val_split(source).image)


def run(source, det_name, limit=None):
    OUT.mkdir(parents=True, exist_ok=True)
    out_path = OUT / f'{source}_{det_name}.jsonl'
    done = set()
    if out_path.exists():
        done = {json.loads(l)['path'] for l in out_path.read_text().splitlines() if l.strip()}
    detector = build_detector(det_name)
    paths = [p for p in image_list(source)[:limit] if p not in done]
    with open(out_path, 'a') as f:
        for i, path in enumerate(paths):
            bgr = cv2.imread(path)
            if bgr is None:
                continue
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            scale = 1.0
            if source != 'expw':
                scale = CROP_UPSCALE / max(rgb.shape[:2])
                rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
            faces = detector(rgb)
            for face in faces:
                face['box'] = [v / scale for v in face['box']]
                if face['keypoints']:
                    face['keypoints'] = {k: [c / scale for c in v] for k, v in face['keypoints'].items()}
            h, w = bgr.shape[:2]
            f.write(json.dumps({'path': path, 'height': h, 'width': w, 'faces': faces}) + '\n')
            f.flush()
            if i % 200 == 0:
                print(f'{source}/{det_name}: {i}/{len(paths)}', flush=True)
    print(f'{source}/{det_name}: fim', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('sources', nargs='*', default=['expw', 'rafdb', 'fer2013'])
    parser.add_argument('--detectors', nargs='*', default=['haar', 'mtcnn'])
    parser.add_argument('--limit', type=int, default=None)
    args = parser.parse_args()
    for source in args.sources:
        for det in args.detectors:
            if source != 'expw' and det == 'haar':
                continue  # o template só precisa dos keypoints do MTCNN
            run(source, det, args.limit)


if __name__ == '__main__':
    main()
