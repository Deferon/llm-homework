"""Проверка расчётов по журналам без моделей и API. Запуск из корня проекта."""
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent

def verify(folder):
    expected = (folder/'Отчёт.md').read_text('utf-8').strip()
    notebook = json.loads((folder/'solution.ipynb').read_text('utf-8'))
    code = [c for c in notebook['cells'] if c['cell_type']=='code']
    if not code or any(c['execution_count'] is None for c in code):
        raise ValueError(f'Есть невыполненные ячейки в {folder.name}')
    outputs = [o for c in code for o in c['outputs']]
    if any(o['output_type']=='error' for o in outputs):
        raise ValueError(f'Ошибка выполнения в {folder.name}')
    markdown = [''.join(o.get('data',{}).get('text/markdown',[])).strip() for o in outputs]
    if expected not in markdown:
        raise ValueError(f'Отчёт отличается от вывода ноутбука в {folder.name}')
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp)
        for f in folder.iterdir():
            if f.is_file() and (f.name=='analysis.py' or f.suffix in {'.json','.jsonl','.csv'}):
                shutil.copyfile(f,target/f.name)
        subprocess.run([sys.executable,'-I','-X','utf8','analysis.py'],cwd=tmp,
                       stdout=subprocess.DEVNULL,check=True,timeout=60)
        if (target/'Отчёт.md').read_text('utf-8').strip()!=expected:
            raise ValueError(f'Итоги не совпадают в {folder.name}')

def main():
    notebooks=sorted(ROOT.glob('0[1-9]-*/**/solution.ipynb'))
    if len(notebooks)!=12:
        raise ValueError(f'Найдено {len(notebooks)} ноутбуков из 12')
    for path in notebooks:
        verify(path.parent)
        print('OK',path.parent.relative_to(ROOT).as_posix())
    print('Проверено 12 отчётов')

if __name__=='__main__':
    main()
