from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision.datasets import MNIST


class MNISTFeatureNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(1, 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.pool = nn.MaxPool2d(2)
        self.fc_feature = nn.Linear(64 * 7 * 7, 128)
        self.fc_logits = nn.Linear(128, 10)

    def forward(self, images):
        x = self.pool(self.conv1(images).relu())
        x = self.pool(self.conv2(x).relu())
        features = self.fc_feature(x.flatten(1)).relu()
        return self.fc_logits(features), features


def pixels(images):
    return torch.from_numpy(np.asarray(images, dtype=np.float32)[:, None] / 255)


def fit_classifier(train, seed, device):
    torch.manual_seed(seed)
    model = MNISTFeatureNet().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    batches = DataLoader(
        TensorDataset(pixels(train.data), train.targets),
        batch_size=128,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    criterion = nn.CrossEntropyLoss()
    for _ in range(5):
        for images, labels in batches:
            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(images.to(device))
            criterion(logits, labels.to(device)).backward()
            optimizer.step()
    return model.eval()


def extract(images_dir, count, seed, classifier=None, device="cuda"):
    data_dir = Path(torch.hub.get_dir()) / "mnist"
    test = MNIST(data_dir, train=False, download=True)
    if classifier is None:
        train = MNIST(data_dir, train=True, download=True)
        model = fit_classifier(train, seed, device)
    else:
        checkpoint = torch.load(classifier, map_location="cpu", weights_only=True)
        model = MNISTFeatureNet()
        model.load_state_dict(checkpoint["state_dict"])
        model = model.to(device).eval()
    generated = []
    for label in range(42, 42 + count):
        with Image.open(images_dir / f"seed-{label}.png") as image:
            generated.append(np.asarray(image.convert("L")))

    features, predictions = [], []
    with torch.inference_mode():
        for images in pixels(test.data).split(512):
            logits, batch_features = model(images.to(device))
            predictions.append(logits.argmax(dim=1).cpu())
            features.append(batch_features.cpu())
        _, sample_features = model(pixels(np.stack(generated)).to(device))
    correct = (torch.cat(predictions) == test.targets).sum().item()
    return sample_features.cpu().numpy(), torch.cat(features).numpy(), correct, model
