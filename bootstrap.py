"""GitHub 源文件整理为课程目录。仅使用标准库，已存在的不同内容不会被覆盖。"""
from pathlib import Path
import hashlib
import zipfile

base = Path(__file__).resolve().parent
bundle = base / 'experiments.zip'
if hashlib.sha256(bundle.read_bytes()).hexdigest() != '060d8b62a1ba6fa9e9d86da3351cc8ad675d5a3a2b760ca3f527dc1b93a0a68d':
    raise SystemExit('实验文件不完整，请重新下载 experiments.zip。')

def save(name, data):
    dest=(base/name).resolve()
    if not dest.is_relative_to(base):
        raise ValueError(name)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if dest.exists():
        if dest.read_bytes()!=data:
            raise FileExistsError(f'请保留或另存已有文件，再使用一个干净目录。{dest}')
    else:
        dest.write_bytes(data)

with zipfile.ZipFile(bundle) as z:
    for name in z.namelist():
        save(name,z.read(name))
for p in base.glob('*.py'):
    if p.name!='bootstrap.py':
        save('src/'+p.name,p.read_bytes())
for name in ['index.html','script.js','style.css']:
    save('frontend/'+name,(base/name).read_bytes())
print('Ready. See README.md for setup and launch commands.')
