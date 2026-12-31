"""python src/check.py：离线核查模型、测试结果、接口、演示图与事件文件。"""
from pathlib import Path
import csv
from io import BytesIO
import json
import numpy as np
import torch
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
from app import app
from predict import ROOT, LIMIT, DEFAULT, load
from model import NAMES

def main():
    for run in ['mlp','cnn','cnn_flip']:
        e=EventAccumulator(str(ROOT/'runs'/run)).Reload()
        with (ROOT/'results'/f'{run}.csv').open() as f:
            rows=list(csv.DictReader(f))
        assert len(rows)==10
        for tag,col in zip(['Loss/train','Loss/val','Accuracy/train','Accuracy/val','LR'],
                           ['train_loss','val_loss','train_acc','val_acc','lr']):
            events=e.Scalars(tag)
            assert [v.step for v in events]==list(range(1,11))
            assert np.allclose([v.value for v in events],[float(r[col]) for r in rows])
        print(run, '10 epochs x 5 tags: OK')
    m=json.loads((ROOT/'results/metrics.json').read_text(encoding='utf8'))
    with (ROOT/'results/predictions.csv').open() as f:
        preds=list(csv.DictReader(f))
    assert len(preds)==10000
    ck=torch.load(DEFAULT,map_location='cpu',weights_only=True)
    assert ck['run']==m['chosen']
    stat=m['policies']['10']
    assert sum(r['review']=='1' for r in preds)==stat['reviewed']
    assert sum(r['review']=='1' and r['true']!=r['pred'] for r in preds)==stat['caught']
    try:
        load(DEFAULT.with_name('missing_test_weight.pth'))
        raise AssertionError('不应接受缺失的模型')
    except FileNotFoundError:
        pass
    with app.test_client() as c:
        assert c.get('/').status_code==200
        assert c.get('/health').json['status']=='ok'
        assert c.get('/model-info').json['labels']==NAMES
        def post(buf, name, code=200):
            r=c.post('/predict',data={'file':(BytesIO(buf),name)})
            assert r.status_code==code, (name,r.status_code,r.json)
            return r.json
        sample=next((ROOT/'dataset/demo').glob('*.png'))
        png=sample.read_bytes()
        assert c.post('/predict').status_code==400
        for buf,name,code in [(b'','a.png',400),(png,'a.jpg',400),(b'abcdef','a.png',400),
                              (png,'a.txt',400),(b'a'*(LIMIT+1),'a.png',413)]:
            post(buf,name,code)
        for fmt,ext in [('JPEG','jpg'),('WEBP','webp')]:
            b=BytesIO()
            Image.open(sample).save(b,format=fmt)
            assert len(post(b.getvalue(),'x.'+ext)['top3'])==3
        for path in sorted((ROOT/'dataset/samples').glob('*.png')):
            result=post(path.read_bytes(),path.name)
            ref=preds[int(path.stem.split('_')[1])]
            assert result['prediction']==NAMES[int(ref['pred'])]
            assert abs(result['confidence']-float(ref['confidence']))<1e-5
        demos=sorted((ROOT/'dataset/demo').glob('*.png'))
        assert len(demos)==100
        safety=[post(p.read_bytes(),p.name) for p in demos]
        print('All 100 held-out images processed. Review:',[p.name for p,r in zip(demos,safety) if r['review']])
        for p,r in zip(demos,safety):
            if r['review'] or p.name in ['demo_12954.png','demo_51046.png','demo_26814.png']:
                print(p.name, r['prediction'],round(r['confidence'],5),r['top3'][1]['label'])
        times=[post(p.read_bytes(),p.name)['latency_ms'] for p in demos[:20] for _ in range(3)]
        print('20 x 3 CPU batch=1 mean, median, p95 (ms):',np.mean(times),np.median(times),np.percentile(times,95))
        print('All checks passed.')

if __name__=='__main__':
    main()
