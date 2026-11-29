"""AP no WIDER FACE (validação) com o protocolo oficial: IoU 0,5, scores normalizados, 1000 limiares, VOC AP,
subconjuntos Easy/Medium/Hard dos .mat de eval_tools/ground_truth.

Reaproveita as funções do port Python da avaliação oficial (github.com/wondervictor/WiderFace-Evaluation),
trocando só a sobreposição de caixas (lá em Cython) por uma versão em numpy.

Uso: python src/eval_wider.py haar mtcnn   -> outputs/wider_ap.csv e outputs/wider_pr_<det>.csv
"""
import sys
import types
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GT_DIR = ROOT / 'data' / 'wider' / 'eval_tools' / 'ground_truth'
PREDS = ROOT / 'outputs' / 'wider_preds'


def bbox_overlaps(boxes, query):
    """IoU entre caixas (N,4) e (K,4) no formato x1,y1,x2,y2, com o +1 de pixel do código oficial."""
    boxes, query = np.asarray(boxes, float), np.asarray(query, float)
    area_b = (boxes[:, 2] - boxes[:, 0] + 1) * (boxes[:, 3] - boxes[:, 1] + 1)
    area_q = (query[:, 2] - query[:, 0] + 1) * (query[:, 3] - query[:, 1] + 1)
    iw = np.minimum(boxes[:, None, 2], query[None, :, 2]) - np.maximum(boxes[:, None, 0], query[None, :, 0]) + 1
    ih = np.minimum(boxes[:, None, 3], query[None, :, 3]) - np.maximum(boxes[:, None, 1], query[None, :, 1]) + 1
    inter = np.clip(iw, 0, None) * np.clip(ih, 0, None)
    union = area_b[:, None] + area_q[None, :] - inter
    return np.where((iw > 0) & (ih > 0), inter / union, 0.0)


sys.modules['bbox'] = types.SimpleNamespace(bbox_overlaps=bbox_overlaps)
sys.path.insert(0, str(ROOT / 'data' / 'wider' / 'WiderFace-Evaluation'))
import evaluation as official  # noqa: E402


def read_preds(det):
    """{evento: {imagem: Nx5 (x, y, w, h, score) ordenado por score decrescente}}. O código oficial supõe essa ordem."""
    preds = {}
    for event_dir in sorted((PREDS / det).iterdir()):
        current = {}
        for txt in event_dir.glob('*.txt'):
            lines = txt.read_text().splitlines()
            boxes = np.array([[float(v) for v in l.split()] for l in lines[2:] if l.strip()], float).reshape(-1, 5)
            current[txt.stem] = boxes[np.argsort(-boxes[:, 4], kind='stable')]
        preds[event_dir.name] = current
    return preds


def evaluate(det, iou_thresh=0.5, thresh_num=1000):
    pred = read_preds(det)
    official.norm_score(pred)
    facebox_list, event_list, file_list, hard, medium, easy = official.get_gt_boxes(str(GT_DIR))
    rows, curves = [], []
    for setting, gt_list in [('easy', easy), ('medium', medium), ('hard', hard)]:
        count_face, pr_curve, missing = 0, np.zeros((thresh_num, 2)), 0
        for i in range(len(event_list)):
            event = str(event_list[i][0][0])
            img_list, sub_gt, gt_bbx = file_list[i][0], gt_list[i][0], facebox_list[i][0]
            for j in range(len(img_list)):
                name = str(img_list[j][0][0])
                gt_boxes = gt_bbx[j][0].astype(float)
                keep = sub_gt[j][0]
                count_face += len(keep)
                pred_info = pred.get(event, {}).get(name)
                if pred_info is None:
                    missing += 1
                    continue
                if len(gt_boxes) == 0 or len(pred_info) == 0:
                    continue
                ignore = np.zeros(gt_boxes.shape[0])
                if len(keep):
                    ignore[keep - 1] = 1
                pred_recall, proposal = official.image_eval(pred_info, gt_boxes, ignore, iou_thresh)
                pr_curve += official.img_pr_info(thresh_num, pred_info, proposal, pred_recall)
        with np.errstate(invalid='ignore', divide='ignore'):
            curve = official.dataset_pr_info(thresh_num, pr_curve, count_face)
        curve = np.nan_to_num(curve)
        ap = official.voc_ap(curve[:, 1], curve[:, 0])
        rows.append({'detector': det, 'subset': setting, 'AP': ap, 'faces': count_face, 'images_missing': missing})
        curves.append(pd.DataFrame({'detector': det, 'subset': setting, 'precision': curve[:, 0], 'recall': curve[:, 1]}))
    return rows, pd.concat(curves)


def main():
    dets = sys.argv[1:] or ['haar', 'mtcnn']
    rows = []
    for det in dets:
        r, curves = evaluate(det)
        rows += r
        curves.to_csv(ROOT / 'outputs' / f'wider_pr_{det}.csv', index=False)
    table = pd.DataFrame(rows)
    table.to_csv(ROOT / 'outputs' / 'wider_ap.csv', index=False)
    print(table.to_string(index=False))


if __name__ == '__main__':
    main()
