"""Fashion-MNIST 官方 IDX 文件、分层拆分、逐图校验和样例导出。"""
import csv
import gzip
import hashlib
from pathlib import Path
import struct
from urllib.request import urlopen
import torch
import numpy as np
from PIL import Image
from model import NAMES

MD5 = {
    'train-images-idx3-ubyte.gz': '8d4fb7e6c68d591d4c3dfef9ec88bf0d',
    'train-labels-idx1-ubyte.gz': '25c81989df183df01b3e8a0aad5dffbe',
    't10k-images-idx3-ubyte.gz': 'bef4ecab320f06d8554ea6380940ec79',
    't10k-labels-idx1-ubyte.gz': 'bb300cfdad3c16e7a12a480ee83cd310',
}
SEED, EPOCHS, BATCH = 2026, 10, 256


def read_idx(folder, name):
    path = folder / name
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        for url in ('https://storage.googleapis.com/tensorflow/tf-keras-datasets/',
                    'https://raw.githubusercontent.com/zalandoresearch/fashion-mnist/master/data/fashion/'):
            try:
                with urlopen(url + name, timeout=100) as response:
                    data = response.read(32_000_000)
                if hashlib.md5(data).hexdigest() != MD5[name]:
                    raise ValueError('校验失败')
                path.write_bytes(data)
                break
            except (OSError, ValueError) as exc:
                print(url + name, exc)
        else:
            raise RuntimeError(f'无法下载 {name}，请按 README 将原始文件放在 {folder}。')
    data = path.read_bytes()
    if hashlib.md5(data).hexdigest() != MD5[name]:
        raise ValueError(f'文件与作者校验值不符，请检查 {path}')
    buf = gzip.decompress(data)
    magic, n = struct.unpack('>II', buf[:8])
    if magic == 2051 and struct.unpack('>II', buf[8:16]) == (28, 28):
        return torch.from_numpy(np.frombuffer(buf, np.uint8, offset=16).copy()).view(n, 1, 28, 28)
    if magic == 2049:
        return torch.from_numpy(np.frombuffer(buf, np.uint8, offset=8).copy()).view(n).long()
    raise ValueError(name)


def dataset(folder, part):
    x = read_idx(folder, f'{part}-images-idx3-ubyte.gz')
    y = read_idx(folder, f'{part}-labels-idx1-ubyte.gz')
    assert len(x) == len(y) and len(y) in (60000, 10000)
    assert torch.bincount(y).tolist() == [len(y) // 10] * 10
    return x, y


def split(y):
    rng = np.random.default_rng(SEED)
    order = np.stack([rng.permutation(np.flatnonzero(y.numpy() == c)) for c in range(10)])
    ids = [torch.tensor(z.flatten()) for z in np.split(order, [5000, 5500, 5990], axis=1)]
    assert torch.equal(torch.cat(ids).sort().values, torch.arange(60000))
    return ids



def prepare(folder, directory):
    directory.mkdir(parents=True, exist_ok=True)
    seen = set()
    with (directory/'dataset_manifest.csv').open('w', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f)
        w.writerow(['source','index','split','label','name','pixel_sha256','sample_file'])
        for part in ('train', 't10k'):
            x,y = dataset(folder, part)
            if part == 'train':
                parts = dict(zip(['train','val','calibration','demo'],split(y)))
            else:
                parts = {'test':torch.arange(len(y))}
            for group, ids in parts.items():
                counts = [0]*10
                for i in ids.tolist():
                    image = x[i,0].numpy()
                    key = hashlib.sha256(image.tobytes()).hexdigest()
                    if key in seen:
                        raise ValueError(f'像素完全重复: {part}/{i}')
                    seen.add(key)
                    label = int(y[i])
                    name = ''
                    if group == 'demo' or (group == 'test' and
                            (counts[label] < 3 or i in (0,7,40,286,966,1152,3625,5806,7778))):
                        sub = 'demo' if group=='demo' else 'samples'
                        name = f'{sub}/{group}_{i:05d}.png'
                        (directory/sub).mkdir(exist_ok=True)
                        Image.fromarray(image).save(directory/name)
                    counts[label] += 1
                    w.writerow([part,i,group,label,NAMES[label],key,name])
                print(group, len(ids), counts)
    assert len(seen)==70000
    print('70,000 unique images. OK')


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('dataset/raw'))
    parser.add_argument('--dest', type=Path, default=Path('dataset'))
    args=parser.parse_args()
    prepare(args.data,args.dest)
