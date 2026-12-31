"""仅在本机启动，容器中可通过 HOST 环境变量设置绑定地址。"""
import os
from pathlib import Path
from flask import Flask, request, jsonify, send_from_directory
import torch
from predict import ROOT, DEFAULT, LIMIT, load, predict

torch.set_num_threads(2)
net, cfg = load(Path(os.environ.get('MODEL_PATH', DEFAULT)))
app = Flask(__name__, static_folder=str(ROOT/'frontend'), static_url_path='/static')
app.config['MAX_CONTENT_LENGTH'] = LIMIT + 65536
app.json.ensure_ascii = False


@app.get('/')
def index():
    return app.send_static_file('index.html')


@app.get('/health')
def health():
    return jsonify(status='ok', model=cfg['run'])


@app.get('/model-info')
def info():
    return jsonify(**cfg, device='cpu', version='1.0')


@app.get('/demo/<int:index>')
def demo(index):
    return send_from_directory(ROOT/'dataset'/'demo', f'demo_{index:05d}.png')


@app.errorhandler(413)
def too_large(error):
    return jsonify(error='图片不能超过 5 MB。'), 413


@app.post('/predict')
def inference():
    f = request.files.get('file')
    if not f or not f.filename:
        return jsonify(error='请先选择图片。'), 400
    data = f.stream.read(LIMIT+1)
    if len(data)>LIMIT:
        return too_large(None)
    try:
        return jsonify(predict(net, cfg, data, f.filename))
    except ValueError as exc:
        return jsonify(error=str(exc)), 400
    except RuntimeError:
        return jsonify(error='推理失败，请检查模型配置后重试。'), 500


if __name__ == '__main__':
    app.run(host=os.environ.get('HOST','127.0.0.1'), port=int(os.environ.get('PORT','5000')),
            debug=False, use_reloader=False)
