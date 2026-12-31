"""在校准集选择温度和阈值，冻结后评测。所有比例存为 0–1。"""
import argparse
import csv
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from model import NAMES, logits, load_model
from prepare_data import dataset, split


def metrics(z, y):
    p = z.softmax(1)
    conf, pred = p.max(1)
    correct = pred == y
    matrix = torch.bincount(10 * y + pred, minlength=100).reshape(10, 10)
    tp = matrix.diag().double()
    precision = tp / matrix.sum(0).clamp_min(1)
    recall = tp / matrix.sum(1).clamp_min(1)
    f1 = 2 * tp / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    bins = []
    ece = 0.
    for k in range(10):
        mask = (conf > k/10) & (conf <= (k+1)/10)
        if mask.any():
            acc = correct[mask].double().mean().item()
            avg = conf[mask].double().mean().item()
            n = int(mask.sum())
            ece += abs(acc-avg) * n / len(y)
            bins.append([k, n, avg, acc])
    assert sum(b[1] for b in bins) == len(y)
    return dict(accuracy=correct.sum().item()/len(y), correct=int(correct.sum()),
                nll=cross_entropy(z, y).item(), macro_f1=f1.mean().item(), ece=ece, bins=bins,
                precision=precision.tolist(), recall=recall.tolist(), f1=f1.tolist(),
                confusion=matrix.tolist())


def policy(p, y, threshold):
    conf, pred = p.max(1)
    review = conf < threshold
    wrong = pred != y
    n, caught, errors = int(review.sum()), int((review & wrong).sum()), int(wrong.sum())
    return dict(threshold=threshold, reviewed=n, caught=caught, missed=errors-caught,
                coverage=1-n/len(y), auto_accuracy=1-(errors-caught)/max(1, len(y)-n),
                review_error_rate=caught/max(n, 1), error_recall=caught/max(errors, 1))


def main():
    arg = argparse.ArgumentParser()
    arg.add_argument('--data', type=Path, default=Path('dataset/raw'))
    arg.add_argument('--out', type=Path, default=Path('repeat'))
    arg.add_argument('--verify', action='store_true', help='仅复核已有最终模型，不改动实验文件')
    args = arg.parse_args()
    torch.set_num_threads(5)
    out = args.out
    results = out/'results'
    if args.verify:
        ck = torch.load(out/'models'/'best_model.pth', map_location='cpu', weights_only=True)
        net, epoch = load_model(out/'models'/'best_model.pth')
        test, labels = dataset(args.data, 't10k')
        pred = logits(net, test) / ck['temperature']
        m = metrics(pred, labels)
        ref = json.loads((results/'metrics.json').read_text(encoding='utf8'))
        assert m['confusion'] == ref['scaled']['confusion']
        assert policy(pred.softmax(1), labels, ck['threshold']) == ref['policies']['10']
        print('Verified', ck['run'], epoch, 'accuracy', m['accuracy'], 'macro-f1', m['macro_f1'])
        return
    x, y = dataset(args.data, 'train')
    _, va, idx, _ = split(y)
    assert np.array_equal(idx.numpy(), np.load(results/'split.npz')['calibration'])
    models, summary = {}, {}
    for arch in ('mlp', 'cnn', 'cnn_flip'):
        net, epoch = load_model(out/'models'/f'{arch}.pth')
        models[arch] = net
        summary[arch] = dict(epoch=epoch, parameters=sum(p.numel() for p in net.parameters()))
        summary[arch]['val_loss'] = cross_entropy(logits(net, x[va]), y[va]).item()
    chosen = min(models, key=lambda k: summary[k]['val_loss'])
    summary['chosen'] = chosen
    cal = logits(models[chosen], x[idx])
    temperatures = [i / 100 for i in range(50, 251)]
    nll = [cross_entropy(cal / t, y[idx]).item() for t in temperatures]
    temp = temperatures[int(np.argmin(nll))]
    cal_p = (cal / temp).softmax(1)
    thresholds = {str(r): torch.quantile(cal_p.max(1).values, r/100).item()
                  for r in (0, 5, 10, 15, 20)}
    thresholds['0'] = 0.
    summary['calibration'] = dict(temperature=temp, nll_before=nll[50], nll_after=min(nll),
                                  thresholds=thresholds, chosen_budget=10)
    ck = torch.load(out/'models'/f'{chosen}.pth', map_location='cpu', weights_only=True)
    params = dict(temperature=temp,threshold=thresholds['10'],labels=NAMES,input_size=[1,28,28],
                  mean=.5,std=.5,run=chosen,epoch=ck['epoch'])
    ck.update(params)
    torch.save(ck, out/'models'/'best_model.pth')
    (out/'models'/'model_config.json').write_text(json.dumps(params, ensure_ascii=False, indent=2),encoding='utf8')
    del x, y
    test, labels = dataset(args.data, 't10k')
    z = {name: logits(net, test) for name, net in models.items()}
    for arch in models:
        summary[arch].update(metrics(z[arch], labels))
    scaled = z[chosen] / temp
    summary['scaled'] = metrics(scaled, labels)
    assert summary['scaled']['confusion'] == summary[chosen]['confusion']
    p = scaled.softmax(1)
    summary['policies'] = {k: policy(p, labels, t) for k, t in thresholds.items()}
    # 在同一批样本上配对比较；逐张图片重采样，避免把模型视为两个独立样本。
    a = (z[chosen].argmax(1) == labels).numpy()
    b = (z['mlp'].argmax(1) == labels).numpy()
    diff = a.astype(int) - b.astype(int)
    rng = np.random.default_rng(2026)
    draws = [rng.choice(diff, len(diff)).mean() for _ in range(2000)]
    summary['paired'] = dict(only_chosen=int((a & ~b).sum()), only_mlp=int((b & ~a).sum()),
                             delta=diff.mean(), ci95=np.quantile(draws, [.025, .975]).tolist())
    score, pred = p.topk(3, dim=1)
    with (results/'predictions.csv').open('w', newline='', encoding='utf8') as f:
        writer = csv.writer(f)
        writer.writerow(['id','true','mlp','cnn','cnn_flip','pred','confidence','second','p2','third','p3','review'])
        for i in range(len(test)):
            writer.writerow([i, int(labels[i]), *(int(z[k][i].argmax()) for k in models), int(pred[i, 0]),
                             float(score[i, 0]), int(pred[i, 1]), float(score[i, 1]),
                             int(pred[i, 2]), float(score[i, 2]), int(score[i, 0] < thresholds['10'])])
    (results/'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf8')
    print('Selected:', chosen)
    for k in ['mlp', 'cnn', 'cnn_flip', 'scaled']:
        print(k, {m: summary[k][m] for m in ['accuracy','macro_f1','nll','ece']})
    print(summary['calibration'], summary['paired'], summary['policies']['10'])
    print('Order:', ' / '.join(NAMES))
    print(np.array(summary[chosen]['confusion']))


if __name__ == '__main__':
    main()
