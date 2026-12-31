# 衣物识别与低置信度复核

使用 Fashion-MNIST 做十类单品识别。后端加载本地 PyTorch 权重，页面支持上传图片、查看前三个类别、耗时与复核建议。权重从随机初始化训练，推理无需云端服务。

[公开源码](https://github.com/yzhenkun57-star/fashion-review-cnn)　[数据集与标签](https://github.com/zalandoresearch/fashion-mnist)　[温度缩放](https://arxiv.org/abs/1706.04599)

## 1. 启动

课程压缩包已按目录整理，可直接进入含 requirements.txt 的文件夹。GitHub 网页版为便于逐个查看文件，将源码平铺在根目录。若从 GitHub 克隆或下载，请先运行 `python bootstrap.py`。它用 Python 标准库校验并展开 experiments.zip，将源码复制到 src 和 frontend，保留原件。无需下载模型以外的第三方权重。

实测环境为 Windows、Python 3.12.16、PyTorch 2.6.0+cpu、torchvision 0.21.0、TensorBoard 2.19.0、Flask 3.1.2。用 64 位 Python 3.12，无需 CUDA。下列命令在项目根目录的 Windows 命令提示符中运行。

```bat
python -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
python src/check.py
python src/predict.py dataset/demo/demo_06263.png
python src/app.py
```

访问 http://127.0.0.1:5000/ 。在“选择图片”中选 dataset/demo 下的 PNG，或点击下方留出样本，再点击“开始识别”。另开终端，进入同一文件夹并激活环境，运行以下命令并打开 http://127.0.0.1:6006/#scalars 。在标签筛选框填入 Accuracy|Loss，Smoothing 设为 0，可同时看到四图。两个服务分别用 Ctrl+C 退出。

```bat
.venv\Scripts\activate.bat
tensorboard --logdir runs --host 127.0.0.1 --port 6006
```

PowerShell 使用 `.\.venv\Scripts\Activate.ps1`。若本机限制脚本，请改用命令提示符，或直接运行 .venv\Scripts\python.exe。Linux 使用 `source .venv/bin/activate`，CPU 环境可先从 PyTorch 官方 CPU 软件源安装匹配的 torch 和 torchvision。

## 2. 数据、复现与复核

[Zalando Research 原始文件与校验值](https://github.com/zalandoresearch/fashion-mnist#download)。上游仓库为 MIT 许可，版权归 Zalando SE（2017），随包保留 dataset/LICENSE-Fashion-MNIST.txt。仅用于教学与实验。原始图像为 28×28 单通道，标签 0 至 9 依次为 T恤、长裤、套衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包、短靴。图片编号从 0 开始，须与来源 train 或 t10k 共同定位。

```bat
python src/prepare_data.py
python src/evaluate.py --out . --verify
python src/train.py --out repeat
python src/evaluate.py --out repeat
python src/predict.py dataset/demo/demo_06263.png --model repeat/models/best_model.pth
tensorboard --logdir repeat/runs --port 6007
```

- prepare_data 校验 dataset/raw 下的四个原始 gzip。缺失时从 TensorFlow 镜像或原作者仓库下载。网络受限可按 src/prepare_data.py 中 MD5 键名手动放入四个原文件，不要解压。课程包已附原始数据。dataset/dataset_manifest.csv 逐行记录来源、原始索引、集合、类别、像素 SHA-256 和导出路径。样例与演示 PNG 均从原始 IDX 无损导出。
- 训练、验证、校准、演示、测试分别为 50000、5000、4900、100、10000 张。正式实验按类别使用种子 2026 拆分，原测试集不重划。训练 10 轮，批量 256、AdamW 初始学习率 0.003、权重衰减 0.001、余弦调度。所有模型按验证交叉熵选择轮次，再从三者中按相同准则选择部署模型。校准集用于拟合温度，按校准置信度第 10 百分位确定复核阈值。演示集不参与上述步骤和测试指标。
- --verify 重新读取正式权重计算混淆矩阵和复核统计。check.py 不需要原始 gzip，逐项检查三个事件目录、预测结果及 Flask 的正常与异常请求。重复训练用新输出路径，旧目录不会被自动清空。新实验由 evaluate.py 写入该目录的 best_model.pth。环境、运算内核差异可能带来微小数值变化。
- 运行 `python src/figures.py` 从当前项目 results 和 runs 重绘曲线、分布、测试样本和混淆矩阵，中文图表需要微软雅黑、思源黑体或黑体。

## 3. 实验记录

|实验目录|变化|最佳轮次|验证损失|测试准确率|宏 F1|
|---|---|---:|---:|---:|---:|
|runs/mlp|全连接基线|10|0.29767|88.27%|88.23%|
|runs/cnn|三层卷积|10|0.21249|91.44%|91.44%|
|runs/cnn_flip|卷积加 50% 水平翻转|10|0.19593|91.91%|91.89%|

models/best_model.pth 保存 cnn_flip 第 10 轮的 state、类别、输入规格、温度 1.12 及阈值 0.69209。三份原始权重同在 models，标准化配置与推理共用 src/model.py。results 下包含逐轮 CSV、split.npz、metrics.json、predictions.csv 和 figures。阈值以下的 1039 张中含 452 个错误，其余 8961 张仍有 357 个错误。单图置信度不保证正确。数据集标签边界、人物穿着、彩色杂乱背景及多件同框都会影响适用性。

## 4. 接口与部署

- GET /health 和 /model-info 分别返回健康状态与模型参数。POST /predict 接收 multipart/form-data 字段 file。支持 JPG、PNG、WebP 静态单图，最多 5 MiB、1200 万像素。页面显示的耗时包含解码、预处理、推理与前三名提取，不含传输。服务不落盘上传内容。
- 测试接口可运行 `curl.exe -F "file=@dataset/demo/demo_06263.png" http://127.0.0.1:5000/predict`。如需切换模型，命令提示符先执行 `set MODEL_PATH=repeat\models\best_model.pth` 再启动服务。
- 可选容器方案仅供本地课程演示。本机未安装 Docker，未实测镜像构建。整理目录后执行 `docker build -t fashion-review:v1 .` 及 `docker run --rm -p 127.0.0.1:5000:5000 fashion-review:v1`。原生 Flask 演示服务不适合直接暴露公网。
- 端口占用时先停止原服务，或用 `set PORT=5010` 再启动。权重不存在或不匹配时检查 models/best_model.pth 和目录整理步骤。TensorBoard 为空时检查当前目录与日志路径。图像不支持时重新导出静态 PNG，避免仅改后缀。

代码、复现实验和文字整理使用了 OpenAI Codex 辅助。训练曲线与测试数据来自本项目本地运行。
