"""Baixa o que a Parte A precisa em data/wider/ (pula o que já existe):
  - WIDER_val.zip e wider_face_split.zip (espelho no Hugging Face, CUHK-CSE/wider_face), ~360 MB;
  - eval_tools.zip oficial (gabaritos Easy/Medium/Hard em .mat e curvas dos baselines publicados);
  - port Python da avaliação oficial (github.com/wondervictor/WiderFace-Evaluation), no commit usado.

Uso: python src/download_wider.py
"""
import subprocess
import urllib.request
import zipfile
from pathlib import Path

WIDER = Path(__file__).resolve().parents[1] / 'data' / 'wider'
HF = 'https://huggingface.co/datasets/CUHK-CSE/wider_face/resolve/main/data/'
ARCHIVES = {
    'WIDER_val': HF + 'WIDER_val.zip',
    'wider_face_split': HF + 'wider_face_split.zip',
    'eval_tools': 'http://shuoyang1213.me/WIDERFACE/support/eval_script/eval_tools.zip',
}
EVAL_REPO = 'https://github.com/wondervictor/WiderFace-Evaluation.git'
EVAL_COMMIT = '53474e0d35ecdd019052d4fff0813ea4037bd0cd'


def main():
    WIDER.mkdir(parents=True, exist_ok=True)
    for name, url in ARCHIVES.items():
        if (WIDER / name).is_dir():
            print(f'{name}: já existe')
            continue
        archive = WIDER / f'{name}.zip'
        if not archive.exists():
            print(f'baixando {url}', flush=True)
            urllib.request.urlretrieve(url, archive.with_suffix('.part'))
            archive.with_suffix('.part').rename(archive)
        with zipfile.ZipFile(archive) as zf:
            zf.extractall(WIDER)
        print(f'{name}: ok')
    repo = WIDER / 'WiderFace-Evaluation'
    if not repo.is_dir():
        subprocess.run(['git', 'clone', '-q', EVAL_REPO, str(repo)], check=True)
        subprocess.run(['git', '-C', str(repo), 'checkout', '-q', EVAL_COMMIT], check=True)
    print('WiderFace-Evaluation: ok')


if __name__ == '__main__':
    main()
