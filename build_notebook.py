"""Gera main.ipynb (análise e figuras do relatório) a partir das saídas em outputs/. Rodar:
    python build_notebook.py && jupyter nbconvert --to notebook --execute --inplace main.ipynb
"""
import nbformat as nbf

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip()))

md(r"""
# Do rosto detectado à expressão: detecção, alinhamento e classificação

Trabalho final de Visão Computacional (CI1026). Pipeline **detecção → alinhamento → classificação de expressões**.
Os classificadores são duas ResNet-18 (ImageNet) com fine-tuning a 112 px no RAF-DB e no FER2013, treinadas por
`src/train_classifier.py` (pesos em `models/`).

- **Parte A:** Haar (Viola-Jones) × MTCNN no WIDER FACE (validação), protocolo oficial.
- **Parte B:** efeito do recorte (anotação, Haar, MTCNN, MTCNN alinhado) na classificação, numa amostra
  balanceada do ExpW.

Este notebook só lê os resultados de `outputs/` (gerados por `run_all.sh`) e produz tabelas e figuras.
""")

code(r"""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.metrics import f1_score

OUT, FIG = Path('outputs'), Path('figures')
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'figure.dpi': 110, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.alpha': 0.25, 'font.size': 10})
CLASSES = ['anger', 'disgust', 'fear', 'happiness', 'sadness', 'surprise', 'neutral']
# Cor segue a entidade nas duas partes (paleta categórica validada para daltonismo).
COLOR = {'anotacao': '#257de0', 'haar': '#f47230', 'mtcnn': '#00b894', 'mtcnn_alinhado': '#f2a600',
         'mtcnn_artigo': '#6a4ce2'}
LABEL = {'anotacao': 'Caixa anotada', 'haar': 'Haar', 'mtcnn': 'MTCNN', 'mtcnn_alinhado': 'MTCNN alinhado',
         'mtcnn_artigo': 'MTCNN (limiar O-Net 0,7)'}
DS = {'rafdb': 'ResNet-18 · RAF-DB', 'fer2013': 'ResNet-18 · FER2013'}
""")

md(r"""
## Parte A · Detecção no WIDER FACE (validação)

**Protocolo** (Yang et al., 2016; código oficial `eval_tools` portado para Python): 3.226 imagens, IoU ≥ 0,5,
scores normalizados para [0, 1], 1.000 limiares, AP no padrão PASCAL VOC. Os subconjuntos Easy, Medium e Hard
são cumulativos (o Hard contém todos os rostos dos outros dois), definidos pela taxa de detecção do EdgeBox.
Os rostos fora do subconjunto avaliado são ignorados (não contam como erro).

**Checagem do avaliador:** usar a própria anotação como predição deu AP = 0,9999 nos três subconjuntos.

**Detectores:**
- **Haar:** `haarcascade_frontalface_default.xml` do OpenCV, `scaleFactor=1.1`, `minNeighbors=3`,
  `minSize=20`. Score = `levelWeights` de `detectMultiScale3`.
- **MTCNN:** pacote `mtcnn` (reimplementação em TensorFlow), parâmetros padrão: menor rosto 20 px,
  limiares P/R/O-Net 0,6 / 0,7 / 0,8.
- **MTCNN (limiar O-Net 0,7):** igual ao anterior, mas com o limiar da última rede do código original (0,7).
  Serve para testar se a diferença em relação ao AP publicado vem do limiar. O menor rosto do original (12 px)
  não pôde ser testado: com ele, uma única imagem de multidão passou de 12 GB de RAM nesta implementação.
""")

code(r"""
ap = pd.read_csv(OUT / 'wider_ap.csv')
ours = ap.pivot(index='detector', columns='subset', values='AP')[['easy', 'medium', 'hard']]
ours.index = [f'{LABEL[d]} (nosso, validação)' for d in ours.index]
published = pd.DataFrame({'easy': [0.413, 0.851], 'medium': [0.333, 0.820], 'hard': [0.137, 0.608]},
                         index=['VJ/Haar (publicado, teste)', 'MTCNN (publicado, teste)'])
table_a = pd.concat([ours, published]).round(3)
display(table_a)
""")

md(r"""
Os valores publicados foram calculados a partir das curvas precisão × revocação que acompanham o `eval_tools`
oficial (`plot/baselines`): VJ no cenário *Ext* (detector usado como veio) e MTCNN no cenário *Int* (treinado
no treino do WIDER). Eles são do **teste**, cujo gabarito não é público; nós avaliamos na **validação**, sorteada
da mesma forma (10% de cada categoria de evento). A comparação é razoável, mas não idêntica.
""")

code(r"""
pr = pd.concat([pd.read_csv(p) for p in sorted(OUT.glob('wider_pr_*.csv'))])
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
for ax, subset in zip(axes, ['easy', 'medium', 'hard']):
    for det, g in pr[pr.subset == subset].groupby('detector'):
        g = g[g.precision > 0]
        a = ap[(ap.detector == det) & (ap.subset == subset)].AP.iloc[0]
        ax.plot(g.recall, g.precision, lw=2, color=COLOR[det], label=f'{LABEL[det]} (AP {a:.3f})')
    ax.set_title(subset.capitalize())
    ax.set_xlabel('Revocação')
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.legend(loc='lower left', fontsize=8, frameon=False)
axes[0].set_ylabel('Precisão')
fig.suptitle('WIDER FACE (validação): precisão × revocação', y=1.02)
fig.tight_layout()
fig.savefig(FIG / 'wider_pr.pdf', bbox_inches='tight')
plt.show()
""")

code(r"""
rows = []
for p in sorted((OUT / 'wider_preds').glob('*_times.csv')):
    t = pd.read_csv(p)
    det = p.stem.replace('_times', '')
    rows.append({'detector': LABEL[det], 'imagens': len(t), 'mediana (s/img)': t.seconds.median(),
                 'p90 (s/img)': t.seconds.quantile(0.9), 'detecções/img (média)': t.n_detections.mean()})
times = pd.DataFrame(rows).round(3)
display(times)
""")

md(r"""
Tempo medido em CPU (4 núcleos), com outros processos disputando a máquina em parte da execução: serve para
comparar ordem de grandeza, não como benchmark. O artigo do MTCNN relata 16 fps em CPU de 2,60 GHz com a
implementação original em MATLAB/Caffe.
""")

md(r"""
## Parte B · Efeito do recorte na classificação (ExpW)

**Dados.** O ExpW (Zhang et al., 2018) traz as fotos originais, a caixa de cada rosto e as mesmas 7 classes.
Amostra: rostos com confiança de anotação ≥ 60, 400 por classe sorteados com semente 42 (o medo tem 411 nessa
faixa), num total de 2.800 rostos em 2.713 imagens. Com classes balanceadas, a acurácia é igual à revocação
média.

**Recortes.** O rosto detectado é o de maior IoU com a caixa anotada, exigindo IoU ≥ 0,4.
- *Caixa anotada:* o recorte do próprio dataset.
- *Haar / MTCNN:* a caixa do detector.
- *MTCNN alinhado:* transformação de similaridade (rotação, escala uniforme e translação) estimada por mínimos
  quadrados medianos (`cv2.estimateAffinePartial2D`, LMEDS), que leva os 5 keypoints do MTCNN a um
  **template**. O template é a mediana dos keypoints do MTCNN nos recortes de validação do dataset de treino de
  cada classificador. Assim, cada rosto é alinhado na geometria em que o classificador aprendeu.

**Métricas.** (a) *Ponta a ponta:* rosto não detectado conta como erro. (b) *Subconjunto comum:* só os rostos
achados pelos dois detectores, todos com os quatro recortes; isola o efeito do recorte. Os IC de 95% vêm de
bootstrap (1.000 reamostragens).
""")

code(r"""
check = pd.read_csv(OUT / 'checkpoint_check.csv')
display(check.round(4))
""")

md(r"""
**Checagem dos classificadores.** Reavaliando os modelos na validação (10% do treino, estratificada, semente 42),
os F1 batem com os obtidos no treino: RAF-DB 0,748 (lr 3e-4, wd 1e-4) e FER2013 0,669 (lr 3e-3, wd 1e-3).
""")

code(r"""
templates = json.loads((OUT / 'templates.json').read_text())
KP = ['olho esq.', 'olho dir.', 'nariz', 'boca esq.', 'boca dir.']
fig, axes = plt.subplots(1, 2, figsize=(6.5, 3.3))
for ax, (ds, t) in zip(axes, templates.items()):
    pts = np.array(t['template'])
    ax.scatter(pts[:, 0], pts[:, 1], s=40, color='#257de0', zorder=3)
    for (x, y), name in zip(pts, KP):
        ax.annotate(name, (x, y), xytext=(4, 4), textcoords='offset points', fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(1, 0); ax.set_aspect('equal')
    ax.set_title(f"{ds}: MTCNN achou {t['detected']}/{t['total']}", fontsize=9)
fig.suptitle('Template de alinhamento (coordenadas normalizadas do recorte)', y=1.02)
fig.tight_layout(); fig.savefig(FIG / 'templates.pdf', bbox_inches='tight'); plt.show()
""")

code(r"""
pred = pd.read_csv(OUT / 'expw_predictions.csv')
cov = pred.groupby('label')[['found_haar', 'found_mtcnn']].mean().reindex(CLASSES)
cov.loc['total'] = pred[['found_haar', 'found_mtcnn']].mean()
cov.columns = ['Haar', 'MTCNN']
display((100 * cov).round(1).rename_axis('cobertura (%)'))
print(f"Achados pelos dois detectores: {(pred.found_haar & pred.found_mtcnn).sum()} de {len(pred)} rostos")
""")

code(r"""
m = pd.read_csv(OUT / 'expw_metrics.csv')
show = m[['classificador', 'recorte', 'cobertura', 'acc_ponta_a_ponta', 'f1_ponta_a_ponta', 'acc_comum', 'f1_comum',
          'f1_comum_ic95_inf', 'f1_comum_ic95_sup']].copy()
display(show.round(3))
""")

code(r"""
conds = ['anotacao', 'haar', 'mtcnn', 'mtcnn_alinhado']
fig, axes = plt.subplots(1, 2, figsize=(11, 3.6), sharey=True)
for ax, ds in zip(axes, DS):
    g = m[m.classificador == ds].set_index('recorte').loc[conds]
    x = np.arange(len(conds))
    err = np.vstack([g.f1_comum - g.f1_comum_ic95_inf, g.f1_comum_ic95_sup - g.f1_comum])
    bars = ax.bar(x, g.f1_comum, width=0.6, color=[COLOR[c] for c in conds], yerr=err, capsize=3,
                  error_kw={'lw': 1, 'ecolor': '#666666'})
    for xi, v, hi_ in zip(x, g.f1_comum, g.f1_comum_ic95_sup):
        ax.text(xi, hi_ + 0.012, f'{v:.3f}', ha='center', fontsize=8, color='#191919')
    ax.set_xticks(x, [LABEL[c] for c in conds], fontsize=8)
    ax.set_title(DS[ds], fontsize=10)
    ax.set_ylim(0, 0.6)
axes[0].set_ylabel('F1 macro (subconjunto comum)')
fig.suptitle('ExpW: F1 macro por tipo de recorte (barra = IC 95% bootstrap)', y=1.02)
fig.tight_layout(); fig.savefig(FIG / 'expw_f1.pdf', bbox_inches='tight'); plt.show()
""")

md(r"""
**Diferenças pareadas.** Os recortes são avaliados nos mesmos rostos, então a comparação certa é pareada: a
cada reamostragem bootstrap, o mesmo conjunto de rostos é usado para as duas condições, e o IC é da diferença
de F1. Se o IC não cruza o zero, a diferença é consistente.
""")

code(r"""
y_all = pred.label.map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
common = (pred.found_haar & pred.found_mtcnn).to_numpy()
y = y_all[common]
f1 = lambda yt, yp: f1_score(yt, yp, labels=range(7), average='macro', zero_division=0)
pairs = [('haar', 'anotacao'), ('mtcnn', 'anotacao'), ('mtcnn', 'haar'), ('mtcnn_alinhado', 'mtcnn')]
rng = np.random.default_rng(0)
idx = [rng.integers(0, len(y), len(y)) for _ in range(1000)]
rows = []
for ds in DS:
    for a, b in pairs:
        pa, pb = pred[f'pred_{ds}_{a}'].to_numpy()[common], pred[f'pred_{ds}_{b}'].to_numpy()[common]
        d = np.array([f1(y[i], pa[i]) - f1(y[i], pb[i]) for i in idx])
        rows.append({'classificador': ds, 'comparação': f'{LABEL[a]} − {LABEL[b]}', 'ΔF1': f1(y, pa) - f1(y, pb),
                     'IC95 inf': np.percentile(d, 2.5), 'IC95 sup': np.percentile(d, 97.5)})
diffs = pd.DataFrame(rows)
diffs['consistente'] = np.sign(diffs['IC95 inf']) == np.sign(diffs['IC95 sup'])
diffs.to_csv(OUT / 'expw_paired_diffs.csv', index=False)
display(diffs.round(3))
""")

md(r"""
**Comparação entre os classificadores.** Os dois têm a mesma arquitetura e receita; só muda o dataset de treino.
Diferença pareada de F1 (RAF-DB − FER2013) em cada recorte, nos mesmos rostos e reamostragens, e com o melhor
recorte de cada um (MTCNN para o RAF-DB, MTCNN alinhado para o FER2013).
""")

code(r"""
pairs_cls = [(c, c) for c in ['anotacao', 'haar', 'mtcnn', 'mtcnn_alinhado']] + [('mtcnn', 'mtcnn_alinhado')]
rows = []
for a, b in pairs_cls:
    pa, pb = pred[f'pred_rafdb_{a}'].to_numpy()[common], pred[f'pred_fer2013_{b}'].to_numpy()[common]
    d = np.array([f1(y[i], pa[i]) - f1(y[i], pb[i]) for i in idx])
    rows.append({'RAF-DB': LABEL[a], 'FER2013': LABEL[b], 'ΔF1 (RAF − FER)': f1(y, pa) - f1(y, pb),
                 'IC95 inf': np.percentile(d, 2.5), 'IC95 sup': np.percentile(d, 97.5)})
cls_diffs = pd.DataFrame(rows)
cls_diffs.to_csv(OUT / 'expw_classifier_diffs.csv', index=False)
display(cls_diffs.round(3))
""")

code(r"""
per_class = m.melt(id_vars=['classificador', 'recorte'], value_vars=[f'f1_{c}' for c in CLASSES],
                   var_name='classe', value_name='F1')
per_class['classe'] = per_class.classe.str[3:]
display(per_class.pivot_table(index=['classificador', 'recorte'], columns='classe', values='F1')[CLASSES].round(2))
""")

md(r"""
**Geometria das caixas.** Por que a caixa anotada pode ser *pior* que a do detector? Comparamos a caixa anotada
com a caixa casada de cada detector.
""")

code(r"""
import sys
sys.path.insert(0, 'src')
from detectors import iou_xywh
sample = pd.read_csv(OUT / 'expw_sample.csv')
dets = {d: {r['path']: r for r in map(json.loads, open(OUT / 'detections' / f'expw_{d}.jsonl'))} for d in ['haar', 'mtcnn']}
rows = []
for _, r in sample.iterrows():
    gt = (r.x, r.y, r.w, r.h)
    for d in dets:
        cands = [(iou_xywh(f['box'], gt), f['box']) for f in dets[d][r.path]['faces']]
        if cands:
            iou, b = max(cands, key=lambda t: t[0])
            if iou >= 0.4:
                rows.append({'detector': LABEL[d], 'IoU': iou, 'área anotada / área detectada': r.w * r.h / (b[2] * b[3]),
                             'Δcentro y / altura': ((r.y + r.h / 2) - (b[1] + b[3] / 2)) / r.h})
geo = pd.DataFrame(rows)
display(geo.groupby('detector').median().round(3).rename_axis('mediana'))
""")

code(r"""
from PIL import Image
paths = sorted((OUT / 'examples').glob('*.png'))
fig, axes = plt.subplots(len(paths), 1, figsize=(6, 1.6 * len(paths)))
for ax, p in zip(np.atleast_1d(axes), paths):
    ax.imshow(Image.open(p)); ax.set_axis_off(); ax.set_title(p.stem, fontsize=8, loc='left')
fig.suptitle('Exemplos: caixa anotada · Haar · MTCNN · MTCNN alinhado (template RAF-DB)', fontsize=9, y=1.0)
fig.tight_layout(); fig.savefig(FIG / 'examples.pdf', bbox_inches='tight'); plt.show()
""")

md(r"""
## Conclusões

Ver `relatorio_final.tex`. Resumo dos números estão nas tabelas acima.
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'}})
nbf.write(nb, 'main.ipynb')
print('main.ipynb gerado')
