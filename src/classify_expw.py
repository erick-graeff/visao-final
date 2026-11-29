"""Parte B: efeito do recorte (anotação, Haar, MTCNN, MTCNN alinhado) na classificação de expressões do ExpW.

1. Template de alinhamento por classificador: mediana dos 5 keypoints do MTCNN nos recortes de validação do
   dataset de treino (RAF-DB ou FER2013), em coordenadas normalizadas [0, 1].
2. Para cada rosto da amostra do ExpW, o rosto detectado é o de maior IoU com a caixa anotada (IoU >= MATCH_IOU).
3. Recortes:
   - anotacao       caixa do ExpW (limite superior: "recorte perfeito" do próprio dataset)
   - haar / mtcnn   caixa do detector
   - mtcnn_alinhado transformação de similaridade (rotação + escala + translação, 4 graus de liberdade) que leva
                    os 5 keypoints ao template do classificador; saída 112 x 112
4. Classificadores: ResNet-18 treinada no RAF-DB e no FER2013 (train_classifier.py). Para o do FER2013 a entrada é convertida
   para cinza (como no treino dele).

Saídas: outputs/templates.json, outputs/expw_predictions.csv, outputs/expw_metrics.csv, outputs/examples/*.png
"""
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score

from detectors import iou_xywh
from fer_models import CHECKPOINTS, CLASS_TO_ID, CLASSES, IMAGE_SIZE, load_model, load_val_split, predict

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'outputs'
DET = OUT / 'detections'
MATCH_IOU = 0.4
KP_ORDER = ['left_eye', 'right_eye', 'nose', 'mouth_left', 'mouth_right']
CLASSIFIERS = CHECKPOINTS  # models/<dataset>_resnet18.pt, gerados por train_classifier.py
CONDITIONS = ['anotacao', 'haar', 'mtcnn', 'mtcnn_alinhado']
N_BOOT = 1000


def read_jsonl(path):
    return {r['path']: r for r in map(json.loads, Path(path).read_text().splitlines()) if r}


def kp_array(kp):
    return np.array([kp[k] for k in KP_ORDER], dtype=np.float32)


def estimate_template(dataset):
    dets = read_jsonl(DET / f'{dataset}_mtcnn.jsonl')
    val = load_val_split(dataset)
    pts, found = [], 0
    for path in val.image:
        rec = dets.get(path)
        if not rec or not rec['faces']:
            continue
        found += 1
        best = max(rec['faces'], key=lambda f: f['score'])
        pts.append(kp_array(best['keypoints']) / np.array([rec['width'], rec['height']], dtype=np.float32))
    pts = np.stack(pts)
    return {'template': np.median(pts, axis=0).tolist(), 'iqr': (np.percentile(pts, 75, 0) - np.percentile(pts, 25, 0)).tolist(),
            'detected': found, 'total': len(val)}


def crop_box(rgb, box):
    x, y, w, h = [int(round(v)) for v in box]
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(rgb.shape[1], x + w), min(rgb.shape[0], y + h)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return None
    return rgb[y0:y1, x0:x1]


def align(rgb, keypoints, template, size=IMAGE_SIZE):
    dst = np.asarray(template, dtype=np.float32) * size
    matrix, _ = cv2.estimateAffinePartial2D(kp_array(keypoints), dst, method=cv2.LMEDS)
    if matrix is None:
        return None
    return cv2.warpAffine(rgb, matrix, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def best_match(faces, gt_box):
    scored = [(iou_xywh(f['box'], gt_box), f) for f in faces]
    if not scored:
        return 0.0, None
    iou, face = max(scored, key=lambda t: t[0])
    return iou, (face if iou >= MATCH_IOU else None)


def build_crops(sample, templates):
    det = {d: read_jsonl(DET / f'expw_{d}.jsonl') for d in ['haar', 'mtcnn']}
    rows, crops = [], {}
    for idx, r in sample.iterrows():
        bgr = cv2.imread(r.path)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        gt = (r.x, r.y, r.w, r.h)
        row = {'idx': idx, 'image': r.image, 'face_id': r.face_id, 'label': r.label, 'gt_w': r.w,
               'faces_in_image': r.faces_in_image}
        crops[(idx, 'anotacao')] = crop_box(rgb, gt)
        for d in ['haar', 'mtcnn']:
            iou, face = best_match(det[d].get(r.path, {'faces': []})['faces'], gt)
            row[f'iou_{d}'] = iou
            row[f'found_{d}'] = face is not None
            crops[(idx, d)] = crop_box(rgb, face['box']) if face else None
            if d == 'mtcnn' and face:
                for ds, tpl in templates.items():
                    crops[(idx, f'mtcnn_alinhado@{ds}')] = align(rgb, face['keypoints'], tpl['template'])
        rows.append(row)
    return pd.DataFrame(rows), crops


def metrics(y, p):
    return accuracy_score(y, p), f1_score(y, p, labels=range(len(CLASSES)), average='macro', zero_division=0)


def bootstrap_f1(y, p, rng):
    n = len(y)
    vals = [f1_score(y[i], p[i], labels=range(len(CLASSES)), average='macro', zero_division=0)
            for i in (rng.integers(0, n, n) for _ in range(N_BOOT))]
    return np.percentile(vals, [2.5, 97.5])


def main():
    templates = {ds: estimate_template(ds) for ds in CLASSIFIERS}
    (OUT / 'templates.json').write_text(json.dumps(templates, indent=2))
    for ds, t in templates.items():
        print(f'template {ds}: MTCNN achou rosto em {t["detected"]}/{t["total"]} recortes de validação', flush=True)

    sample = pd.read_csv(OUT / 'expw_sample.csv')
    info, crops = build_crops(sample, templates)
    y_all = info.label.map(CLASS_TO_ID).to_numpy()
    preds = info.copy()
    for ds, ckpt in CLASSIFIERS.items():
        model = load_model(ckpt)
        for cond in CONDITIONS:
            key = f'mtcnn_alinhado@{ds}' if cond == 'mtcnn_alinhado' else cond
            images, where = [], []
            for i in range(len(info)):
                c = crops.get((info.idx[i], key))
                if c is None:
                    continue
                im = Image.fromarray(c)
                images.append(im.convert('L') if ds == 'fer2013' else im)
                where.append(i)
            p, _ = predict(model, images)
            col = np.full(len(info), -1)
            col[where] = p
            preds[f'pred_{ds}_{cond}'] = col
        print(f'classificador {ds}: ok', flush=True)
    preds.to_csv(OUT / 'expw_predictions.csv', index=False)

    # Métricas: (a) ponta a ponta, rosto não detectado conta como erro; (b) subconjunto comum (achado por todos).
    common = preds.found_haar & preds.found_mtcnn
    rng = np.random.default_rng(42)
    rows = []
    for ds in CLASSIFIERS:
        for cond in CONDITIONS:
            p = preds[f'pred_{ds}_{cond}'].to_numpy()
            acc_e2e, f1_e2e = metrics(y_all, p)
            yc, pc = y_all[common.to_numpy()], p[common.to_numpy()]
            acc_c, f1_c = metrics(yc, pc)
            lo, hi = bootstrap_f1(yc, pc, rng)
            per_class = f1_score(yc, pc, labels=range(len(CLASSES)), average=None, zero_division=0)
            rows.append({'classificador': ds, 'recorte': cond, 'cobertura': float((p >= 0).mean()),
                         'acc_ponta_a_ponta': acc_e2e, 'f1_ponta_a_ponta': f1_e2e,
                         'n_comum': int(common.sum()), 'acc_comum': acc_c, 'f1_comum': f1_c,
                         'f1_comum_ic95_inf': lo, 'f1_comum_ic95_sup': hi,
                         **{f'f1_{c}': v for c, v in zip(CLASSES, per_class)}})
    table = pd.DataFrame(rows)
    table.to_csv(OUT / 'expw_metrics.csv', index=False)
    print(table[['classificador', 'recorte', 'cobertura', 'f1_ponta_a_ponta', 'f1_comum', 'f1_comum_ic95_inf',
                 'f1_comum_ic95_sup']].to_string(index=False))

    # Exemplos para o relatório: um rosto por classe, achado pelos dois detectores.
    ex_dir = OUT / 'examples'
    ex_dir.mkdir(exist_ok=True)
    picks = preds[common].groupby('label').head(1)
    for _, r in picks.iterrows():
        tiles = []
        for key in ['anotacao', 'haar', 'mtcnn', 'mtcnn_alinhado@rafdb']:
            c = crops.get((r.idx, key))
            tiles.append(cv2.resize(c, (IMAGE_SIZE, IMAGE_SIZE)) if c is not None else np.zeros((IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8))
        cv2.imwrite(str(ex_dir / f'{r.label}.png'), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))


if __name__ == '__main__':
    main()
