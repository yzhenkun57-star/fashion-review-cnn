"""三个实验共用的模型、输入变换与权重加载方法。"""
import torch
from torch import nn
from torchvision import transforms

NAMES = ['T恤', '长裤', '套衫', '连衣裙', '外套', '凉鞋', '衬衫', '运动鞋', '包', '短靴']

PREPROCESS = transforms.Compose([
    transforms.Resize((28, 28), antialias=True),
    transforms.ConvertImageDtype(torch.float32),
    transforms.Normalize((.5,), (.5,))
])

def classifier(arch):
    if arch == 'mlp':
        return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(),
                             nn.Dropout(.25), nn.Linear(128, 10))
    if arch != 'cnn':
        raise ValueError(arch)
    layers = []
    for a, b in [(1, 16), (16, 32), (32, 48)]:
        layers.extend([nn.Conv2d(a, b, 3, padding=1, bias=False),
                       nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2)])
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(48 * 3 * 3, 96),
                         nn.ReLU(), nn.Dropout(.25), nn.Linear(96, 10))


def normalize(x):
    return PREPROCESS(x)


@torch.no_grad()
def logits(net, x, batch_size=256):
    net.eval()
    return torch.cat([net(normalize(b)) for b in x.split(batch_size)])


def load_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = classifier(checkpoint['arch'])
    model.load_state_dict(checkpoint['state'])
    return model.eval(), checkpoint['epoch']


