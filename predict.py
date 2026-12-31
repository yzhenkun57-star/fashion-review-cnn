"""单图 CLI，输入预处理和 Flask 服务完全共用。"""
import argparse
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image, ImageOps, UnidentifiedImageError
import torch
from torchvision.transforms.functional import pil_to_tensor
from model import classifier, normalize, NAMES

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT/'models'/'best_model.pth'
FORMATS = {'.jpg':'JPEG', '.jpeg':'JPEG', '.png':'PNG', '.webp':'WEBP'}
LIMIT = 5 * 1024 * 1024


def load(path=DEFAULT):
    ck = torch.load(path, map_location='cpu', weights_only=True)
    if ck['labels'] != NAMES or ck['input_size'] != [1, 28, 28] or ck['temperature'] <= 0:
        raise ValueError('权重与输入配置不兼容')
    net = classifier(ck['arch'])
    net.load_state_dict(ck['state'])
    return net.eval(), {k: ck[k] for k in ('run','epoch','labels','input_size','temperature','threshold')}


def decode(data, filename):
    ext = Path(filename).suffix.lower()
    if ext not in FORMATS:
        raise ValueError('仅支持 JPG、PNG、WebP 文件。')
    if not 0 < len(data) <= LIMIT:
        raise ValueError('图片不能为空且不能超过 5 MB。')
    try:
        with Image.open(BytesIO(data)) as img:
            if img.format != FORMATS[ext]:
                raise ValueError('图片实际格式与扩展名不一致。')
            if img.width * img.height > 12_000_000 or getattr(img,'is_animated',False):
                raise ValueError('请使用 1200 万像素以内的静态图片。')
            img = ImageOps.exif_transpose(img).convert('L')
            return normalize(pil_to_tensor(img)).unsqueeze(0)
    except (OSError, SyntaxError, UnidentifiedImageError, Image.DecompressionBombError) as exc:
        raise ValueError('无法解码图片，请检查文件是否损坏。') from exc


@torch.inference_mode()
def predict(net, cfg, data, filename):
    start = perf_counter()
    x = decode(data, filename)
    score, labels = (net(x)[0] / cfg['temperature']).softmax(0).topk(3)
    top = [{'label': NAMES[i], 'score': float(s)} for i,s in zip(labels.tolist(),score)]
    return dict(prediction=top[0]['label'], confidence=top[0]['score'], top3=top,
                review=top[0]['score'] < cfg['threshold'], threshold=cfg['threshold'],
                latency_ms=round((perf_counter()-start)*1000, 3), run=cfg['run'])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('image', type=Path)
    p.add_argument('--model', type=Path, default=DEFAULT)
    args = p.parse_args()
    torch.set_num_threads(2)
    with args.image.open('rb') as f:
        result = predict(*load(args.model), f.read(LIMIT+1), args.image.name)
    print(json.dumps(result, ensure_ascii=False, indent=2))
