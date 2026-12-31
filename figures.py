"""从提交的训练日志和逐张预测记录重绘统计图。"""
import csv
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

root=Path(__file__).resolve().parents[1]
out=root/'results'
figs=out/'figures'
figs.mkdir(exist_ok=True)
m=json.loads((out/'metrics.json').read_text(encoding='utf8'))
names=json.loads((out/'config.json').read_text(encoding='utf8'))['labels']
plt.rcParams.update({'font.sans-serif':['Microsoft YaHei','Noto Sans CJK SC','SimHei','DejaVu Sans'],
    'font.size':12, 'text.color':'#19344b','axes.labelcolor':'#334e63','axes.edgecolor':'#c9d3dc',
    'xtick.color':'#405971','ytick.color':'#405971','axes.spines.top':False,'axes.spines.right':False,
    'axes.unicode_minus':False,'savefig.dpi':180})
def save(f,name):
    f.savefig(figs/(name+'.png'),bbox_inches='tight',pad_inches=.13,facecolor='white')
    plt.close(f)

runs=['mlp','cnn','cnn_flip']
colors=['#986026','#5077b6','#007c6b']
events={k:EventAccumulator(str(root/'runs'/k)).Reload() for k in runs}
f,axes=plt.subplots(2,2,figsize=(11,6.3),layout='constrained')
for ax,(tag,title) in zip(axes.flat,[('Loss/train','训练集交叉熵'),('Loss/val','验证集交叉熵'),
                                   ('Accuracy/train','训练准确率（%）'),('Accuracy/val','验证准确率（%）')]):
    for k,color in zip(runs,colors):
        vals=events[k].Scalars(tag)
        ax.plot([v.step for v in vals],[v.value*(100 if 'Accuracy' in tag else 1) for v in vals],
                'o-',ms=4,lw=2,color=color,label=k)
    ax.set_title(title,loc='left',fontweight='bold')
    ax.grid(axis='y',color='#e5ecf2')
    ax.set_xticks(range(1,11))
    ax.set_xlabel('Epoch')
    ax.legend(fontsize=9,frameon=False,ncol=1,loc='upper right' if tag.startswith('Loss') else 'lower right')
save(f,'curves')

cm=np.array(m['scaled']['confusion'])
f,ax=plt.subplots(figsize=(9,6.1))
cmap=LinearSegmentedColormap.from_list('cells',['#f5f8fb','#b2cedf','#5c8bb3','#17365d'])
ax.imshow(cm**.55,cmap=cmap,aspect='auto')
for (i,j),n in np.ndenumerate(cm):
    ax.text(j,i,str(n) if n else '·',ha='center',va='center',fontsize=12,
            weight='bold' if i==j or n>=40 else 'normal',color='white' if i==j else '#a03c16' if n>=40 else '#465b6f')
ax.set(xticks=range(10),yticks=range(10),xticklabels=names,yticklabels=names,
       xlabel='预测类别',ylabel='真实类别')
ax.xaxis.tick_top();ax.xaxis.set_label_position('top');ax.tick_params(length=0,pad=6)
save(f,'confusion')

with (root/'dataset/dataset_manifest.csv').open(encoding='utf-8-sig') as fin:
    stats=np.zeros((5,10),int)
    for row in csv.DictReader(fin):
        stats[['train','val','calibration','demo','test'].index(row['split']),int(row['label'])]+=1
f,ax=plt.subplots(figsize=(10.5,3.25))
bottom=np.zeros(10)
for row,tag,col in zip(stats,['训练','验证','校准','演示','测试'],['#204b75','#5585ad','#89aecb','#e0ad47','#269484']):
    ax.bar(names,row,bottom=bottom,width=.68,label=tag,color=col)
    bottom+=row
for i,n in enumerate(bottom):
    ax.text(i,n+80,str(int(n)),ha='center',fontsize=11)
ax.set_ylabel('样本数（张）');ax.set_ylim(0,7800)
ax.legend(ncol=5,frameon=False,loc='lower center',bbox_to_anchor=(.5,1))
save(f,'distribution')

with (out/'predictions.csv').open() as file:
    rows=list(csv.DictReader(file))
for key,ids,ncol in [('samples',[19,2,1,13,6,8,4,9,18,0],5),('cases',[0,2,7,13,18,40,1152,5806],4)]:
    f,axes=plt.subplots(2,ncol,figsize=(10.5,5.25 if ncol==5 else 5.95))
    for ax,i in zip(axes.flat,ids):
        item=rows[i]
        a,b=names[int(item['true'])],names[int(item['pred'])]
        ax.imshow(Image.open(root/f'dataset/samples/test_{i:05d}.png'),cmap='gray',vmin=0,vmax=255,interpolation='nearest')
        ax.set_xticks([]);ax.set_yticks([])
        name=f'{a}    #{i:05d}' if ncol==5 else f'#{i:05d}  {a} → {b}\n{float(item["confidence"]):.2%}'
        ax.set_xlabel(name,fontsize=12,color='#17365d' if a==b else '#ac4519')
    f.subplots_adjust(wspace=.17,hspace=.45 if ncol==5 else .54)
    save(f,key)
