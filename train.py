"""独立训练 MLP、CNN 和水平翻转 CNN。以验证交叉熵最小为保存依据。"""
from pathlib import Path
import argparse
import csv
import json
import platform
import time
import numpy as np
import torch
from torch import nn
from torch.utils.data import TensorDataset, DataLoader, BatchSampler, RandomSampler
from model import NAMES, classifier, normalize, logits
from prepare_data import SEED, BATCH, EPOCHS, MD5, dataset, split

def train(arch, x, y, tr, va, out):
    from torch.utils.tensorboard import SummaryWriter
    torch.manual_seed(SEED)
    shuffle = torch.Generator().manual_seed(SEED)
    base = 'mlp' if arch == 'mlp' else 'cnn'
    model = classifier(base)
    batches = BatchSampler(RandomSampler(tr, generator=shuffle), BATCH, drop_last=False)
    # 批量索引 TensorDataset，避免将一批图像拆成单张再拼接。
    loader = DataLoader(TensorDataset(x[tr],y[tr]), batch_size=None, sampler=batches,
                        generator=torch.Generator().manual_seed(SEED), num_workers=0)
    flip_rng = torch.Generator().manual_seed(SEED+1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, EPOCHS, eta_min=.0001)
    loss_fn = nn.CrossEntropyLoss()
    best = float('inf')
    print(arch, 'parameters', sum(p.numel() for p in model.parameters()), flush=True)
    with SummaryWriter(str(out/'runs'/arch)) as log, (out/'results'/f'{arch}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['epoch', 'train_loss', 'val_loss', 'train_acc', 'val_acc', 'lr', 'seconds'])
        for epoch in range(1, EPOCHS + 1):
            start = time.perf_counter()
            model.train()
            total = hits = 0
            for xb, yb in loader:
                if arch == 'cnn_flip':
                    mask = torch.rand(len(xb),generator=flip_rng) < .5
                    xb[mask] = xb[mask].flip(-1)
                optimizer.zero_grad(set_to_none=True)
                z = model(normalize(xb))
                loss = loss_fn(z, yb)
                loss.backward()
                optimizer.step()
                total += loss.item() * len(yb)
                hits += (z.detach().argmax(1) == yb).sum().item()
            pred = logits(model, x[va])
            val = loss_fn(pred, y[va]).item()
            scores = {'Loss/train': total/len(tr), 'Loss/val': val,
                      'Accuracy/train': hits/len(tr),
                      'Accuracy/val': (pred.argmax(1) == y[va]).sum().item()/len(va),
                      'LR': optimizer.param_groups[0]['lr']}
            for key, value in scores.items():
                log.add_scalar(key, value, epoch)
            log.flush()
            seconds = time.perf_counter() - start
            writer.writerow([epoch, *scores.values(), round(seconds, 3)])
            f.flush()
            print(arch, epoch, {k: round(v, 5) for k, v in scores.items()}, f'{seconds:.1f}s', flush=True)
            if val < best:
                best = val
                torch.save({'arch': base, 'run': arch, 'state': model.state_dict(), 'epoch': epoch},
                           out/'models'/f'{arch}.pth')
            schedule.step()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', type=Path, default=Path('dataset/raw'))
    parser.add_argument('--out', type=Path, default=Path('repeat'))
    args = parser.parse_args()
    out = args.out
    if any((out/z).exists() for z in ['runs','models','results']):
        parser.error('输出目录非空，请用 --out 指定新目录以保留已有实验。')
    torch.set_num_threads(5)
    torch.use_deterministic_algorithms(True)
    (out/'models').mkdir(parents=True, exist_ok=True)
    x, y = dataset(args.data, 'train')
    tr, va, ca, demo = split(y)
    out_results=out/'results'
    out_results.mkdir(parents=True)
    np.savez_compressed(out_results/'split.npz', train=tr.numpy(), val=va.numpy(), calibration=ca.numpy(), demo=demo.numpy())
    cfg = dict(seed=SEED, epochs=EPOCHS, batch=BATCH, device='cpu', threads=torch.get_num_threads(),
               python=platform.python_version(), torch=str(torch.__version__), numpy=np.__version__,
               system=platform.system(), md5=MD5, labels=NAMES)
    (out_results/'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False), encoding='utf8')
    for arch in ['mlp', 'cnn', 'cnn_flip']:
        train(arch, x, y, tr, va, out)


if __name__ == '__main__':
    main()
