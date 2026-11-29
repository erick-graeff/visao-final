"""Classificadores de expressão: ResNet-18 (ImageNet) com fine-tuning a 112 px no RAF-DB e no FER2013.

Reúne o que o treino (train_classifier.py) e a avaliação usam em comum: classes, leitura das pastas,
split de validação (10% do treino, estratificado, semente 42), transforms e a construção do modelo.
O teste oficial dos dois datasets nunca é lido.
"""
from pathlib import Path

import pandas as pd
import timm
import torch
from sklearn.model_selection import train_test_split
from torchvision import transforms

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / 'models'
KAGGLE_HANDLES = {'rafdb': 'shuvoalok/raf-db-dataset', 'fer2013': 'msambare/fer2013'}
# Checkpoint final de cada dataset (gerado por train_classifier.py com os hiperparâmetros de HPARAMS).
CHECKPOINTS = {ds: MODELS / f'{ds}_resnet18.pt' for ds in KAGGLE_HANDLES}

SEED = 42
IMAGE_SIZE = 112
CLASSES = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral']
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}
RAF_ID_TO_CLASS = {1: 'surprise', 2: 'fear', 3: 'disgust', 4: 'happiness', 5: 'sadness', 6: 'anger', 7: 'neutral'}
TEXT_LABELS = {'angry': 'anger', 'disgust': 'disgust', 'fear': 'fear', 'happy': 'happiness',
               'sad': 'sadness', 'surprise': 'surprise', 'neutral': 'neutral'}
IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp'}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
TRAIN_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(10),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.9, 1.0)),
    transforms.ColorJitter(brightness=0.15),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')


def data_dir(dataset):
    """Baixa o dataset do Kaggle (ou reaproveita o cache do kagglehub) e devolve a pasta com train/ e test/."""
    import kagglehub
    path = Path(kagglehub.dataset_download(KAGGLE_HANDLES[dataset]))
    return path / 'DATASET' if dataset == 'rafdb' else path


def load_train_val(dataset):
    """Pasta train/<classe>/<imagem> -> (treino, validação), com validação = 10% estratificado, semente 42."""
    root = data_dir(dataset) / 'train'
    rows = []
    for class_dir in sorted(p for p in root.iterdir() if p.is_dir()):
        name = class_dir.name
        label = RAF_ID_TO_CLASS[int(name)] if name.isdigit() else TEXT_LABELS[name.lower()]
        for path in sorted(class_dir.iterdir()):
            if path.suffix.lower() in IMAGE_EXTENSIONS:
                rows.append({'image': str(path), 'label': label})
    frame = pd.DataFrame(rows)
    train, val = train_test_split(frame, test_size=0.1, random_state=SEED, stratify=frame.label)
    return train.reset_index(drop=True), val.reset_index(drop=True)


def load_val_split(dataset):
    return load_train_val(dataset)[1]


def build_model(pretrained=True):
    return timm.create_model('resnet18', pretrained=pretrained, num_classes=len(CLASSES))


def load_model(checkpoint):
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(checkpoint, map_location=DEVICE, weights_only=True))
    return model.to(DEVICE).eval()


@torch.no_grad()
def predict(model, pil_images, batch_size=128):
    """pil_images: lista de PIL.Image (qualquer modo; é convertida para RGB). Devolve (pred, probs)."""
    preds, probs = [], []
    for start in range(0, len(pil_images), batch_size):
        batch = torch.stack([EVAL_TRANSFORM(im.convert('RGB')) for im in pil_images[start:start + batch_size]])
        p = torch.softmax(model(batch.to(DEVICE)), dim=1).cpu()
        probs.append(p)
        preds.append(p.argmax(1))
    return torch.cat(preds).numpy(), torch.cat(probs).numpy()
