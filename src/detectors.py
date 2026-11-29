"""Detectores de rosto usados no trabalho: Haar (Viola-Jones, OpenCV) e MTCNN (pacote `mtcnn`).

Todos devolvem uma lista de dicionários {'box': (x, y, w, h), 'score': float, 'keypoints': dict | None},
com a imagem de entrada em RGB (uint8, H x W x 3).
"""
import cv2
import numpy as np

# Parâmetros do Haar: minSize=20 para não descartar de saída os rostos pequenos do WIDER, e minNeighbors=3 porque a curva precisão x
# revocação é traçada variando o limiar sobre o score (levelWeights), não sobre minNeighbors.
HAAR_PARAMS = dict(scaleFactor=1.1, minNeighbors=3, minSize=(20, 20))
MTCNN_MIN_FACE = 20


class HaarDetector:
    name = 'haar'

    def __init__(self, **params):
        self.params = {**HAAR_PARAMS, **params}
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

    def __call__(self, image_rgb):
        gray = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2GRAY)
        boxes, _, weights = self.cascade.detectMultiScale3(gray, outputRejectLevels=True, **self.params)
        out = []
        for box, weight in zip(np.asarray(boxes).reshape(-1, 4), np.asarray(weights).reshape(-1)):
            out.append({'box': tuple(int(v) for v in box), 'score': float(weight), 'keypoints': None})
        return out


class MTCNNDetector:
    name = 'mtcnn'

    def __init__(self, min_face_size=MTCNN_MIN_FACE, device='CPU:0', **thresholds):
        import os
        os.environ.setdefault('TF_CPP_MIN_LOG_LEVEL', '3')
        from mtcnn import MTCNN
        self.model = MTCNN(device=device)
        self.min_face_size = min_face_size
        self.thresholds = thresholds

    def __call__(self, image_rgb):
        result = self.model.detect_faces(image_rgb, min_face_size=self.min_face_size, **self.thresholds)
        out = []
        for face in result:
            x, y, w, h = face['box']
            kp = {k: tuple(float(c) for c in v) for k, v in face['keypoints'].items()}
            out.append({'box': (int(x), int(y), int(w), int(h)), 'score': float(face['confidence']), 'keypoints': kp})
        return out


def build_detector(name):
    if name == 'haar':
        return HaarDetector()
    if name == 'mtcnn':
        return MTCNNDetector()
    if name == 'mtcnn_artigo':
        # Limiares do código original (P-Net 0,6, R-Net 0,7, O-Net 0,7; o pacote usa 0,8 na O-Net), para checar
        # a diferença em relação ao AP publicado. Menor rosto mantido em 20 px: com 12 px, uma única imagem de
        # multidão do WIDER passa de 12 GB de RAM nesta implementação (candidatos demais da P-Net).
        return MTCNNDetector(min_face_size=20, threshold_pnet=0.6, threshold_rnet=0.7, threshold_onet=0.7)
    raise ValueError(name)


def iou_xywh(a, b):
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0
