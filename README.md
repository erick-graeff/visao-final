# Trabalho final de Visão Computacional: do rosto detectado à expressão

Pipeline de detecção → alinhamento → classificação de expressões. Os classificadores são ResNet-18 (ImageNet)
com fine-tuning a 112 px no RAF-DB e no FER2013 (`src/train_classifier.py`); os pesos finais estão em `models/`.

## Objetivo
Avaliar as duas etapas que vêm antes do classificador de expressões. Na **Parte A (detecção)**, medimos quanto o
Haar (Viola-Jones, OpenCV) e o MTCNN acertam no WIDER FACE (validação), pelo protocolo oficial (AP com IoU 0,5 nos
subconjuntos Easy, Medium e Hard), e a que custo de tempo. Na **Parte B (recorte e alinhamento)**, medimos quanto o
classificador perde ao trocar o recorte anotado pelo de um detector real e quanto o alinhamento pelos 5 keypoints do
MTCNN recupera. A Parte B usa o ExpW (fotos originais, caixa anotada, mesmas 7 classes), numa amostra balanceada de
2.800 rostos (400 por classe, confiança ≥ 60).

## Dados (todos públicos, sem pedido de acesso)
| Dataset | Uso | Tamanho baixado |
|---|---|---|
| WIDER FACE, validação (Hugging Face `CUHK-CSE/wider_face`) + `eval_tools` oficiais | Parte A | ~370 MB |
| ExpW (Kaggle `mohammedaaltaha/expwds`, arquivo por arquivo) | Parte B | ~110 MB (de 8,1 GB) |
| RAF-DB (Kaggle `shuvoalok/raf-db-dataset`) e FER2013 (Kaggle `msambare/fer2013`); o teste oficial nunca é lido | treino dos classificadores, template de alinhamento | ~60 MB e ~140 MB |

## Como rodar
```bash
./run_all.sh > logs/run_all.log 2>&1   # retomável: se parar, rode de novo
```
Ambiente: `pip install -r requirements.txt` (Python 3.13; o treino usa GPU, testado numa GTX 1060 3GB). Etapas:

| Script | O que faz | Saída |
|---|---|---|
| `src/download_wider.py` | baixa WIDER val, `eval_tools` e o port Python da avaliação | `data/wider/` |
| `src/detect_wider.py haar\|mtcnn\|mtcnn_artigo` | detecção no WIDER val (formato oficial) | `outputs/wider_preds/` |
| `src/eval_wider.py` | AP Easy/Medium/Hard + curvas PR (port Python do código oficial) | `outputs/wider_ap.csv` |
| `src/sample_expw.py` | amostra balanceada + download | `outputs/expw_sample.csv` |
| `src/train_classifier.py rafdb\|fer2013` | fine-tuning da ResNet-18 (~7 e ~16 min) | `models/` |
| `src/verify_checkpoints.py` | reavalia os pesos de `models/` na validação | `outputs/checkpoint_check.csv` |
| `src/detect_expw.py` | Haar e MTCNN no ExpW; MTCNN nos recortes de validação do RAF-DB/FER2013 | `outputs/detections/` |
| `src/classify_expw.py` | templates, recortes, classificação, métricas, exemplos | `outputs/expw_metrics.csv` |

Depois do pipeline, o notebook com as análises e as figuras do relatório (salvas em `figures/`):
```bash
python build_notebook.py
jupyter nbconvert --to notebook --execute --inplace main.ipynb
```

## Baselines publicados (WIDER FACE)
Calculados a partir das curvas PR distribuídas no `eval_tools` oficial (`plot/baselines`), com o mesmo VOC AP:

| Método | Easy | Medium | Hard | Conjunto |
|---|---|---|---|---|
| VJ (Viola-Jones) | 0,413 | 0,333 | 0,137 | teste, cenário "Ext" (detector usado como veio) |
| MTCNN | 0,851 | 0,820 | 0,608 | teste, cenário "Int" (treinado no treino do WIDER) |

Nós avaliamos na validação (o gabarito do teste não é público). A validação e o teste foram sorteados da mesma
forma (40/10/50 por categoria de evento), então a comparação é razoável, mas não idêntica.
