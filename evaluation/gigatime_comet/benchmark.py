"""Prepare the author's H&E images and score the COMET marker predictions."""

import argparse
import gzip
import json
import pickle
import shutil
from hashlib import file_digest
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

import cv2
import numpy as np
from scipy.stats import pearsonr
from skimage.measure import label, regionprops

OUTPUT = Path("/outputs")
DATA_URL = (
    "https://www.dropbox.com/scl/fi/8ampg43fs2yowt9y6vvr1/sample_test_data.zip"
    "?rlkey=bkg4w183qnvkh2dudqy3d8lsg&st=j2l463ug&dl=1"
)
DATA_SHA256 = "cd1212b361f7bfe4f7f01779a59f437c691fd43a684d7b5f584c37bf7d0e2601"
CHANNELS = 23
MARKERS = (0, *range(3, CHANNELS))


def verify_dataset(path):
    with path.open("rb") as file:
        actual = file_digest(file, "sha256").hexdigest()
    if actual != DATA_SHA256:
        raise ValueError(f"Unexpected GigaTIME data SHA-256 for {path}")


def samples(archive):
    prefix = "sample_test_data/data/"
    stems = sorted(
        name[len(prefix) : -7]
        for name in archive.namelist()
        if name.startswith(prefix) and name.endswith("_he.png")
    )
    if len(stems) != 50 or any("/" in stem or "\\" in stem for stem in stems):
        raise ValueError("Expected 50 H&E patches in the official test ZIP")
    for stem in stems:
        yield (
            stem,
            f"{prefix}{stem}_he.png",
            f"{prefix}{stem}_comet_binary_thres_labels.pkl.gz",
        )


def prepare(dataset):
    if dataset.exists():
        verify_dataset(dataset)
    else:
        with TemporaryDirectory(dir=OUTPUT) as staging:
            download = Path(staging) / dataset.name
            with urlopen(DATA_URL, timeout=90) as source, download.open("wb") as target:
                shutil.copyfileobj(source, target)
            verify_dataset(download)
            download.replace(dataset)

    images = OUTPUT / "images"
    images.mkdir(exist_ok=True)
    with ZipFile(dataset) as archive:
        for stem, image, _ in samples(archive):
            (images / f"{stem}_he.png").write_bytes(archive.read(image))


def target_mask(payload):
    data = pickle.loads(gzip.decompress(payload))
    packed = data["comet_array_binary"]
    mask = (
        np.unpackbits(packed, axis=-1)[..., : data["original_last_dim"]]
        .reshape(data["original_shape"])
        .astype(np.uint8, copy=True)
    )
    result = np.zeros_like(mask)
    # The official benchmark assigns DAPI, TRITC and Cy5 to nuclei.
    for channels, labels in (
        (slice(3), data["labels_dapi"]),
        (slice(3, CHANNELS), data["labels_dapi_expanded"]),
    ):
        source = mask[..., channels]
        source[labels == 0] = 0
        for region in regionprops(label(labels)):
            y0, x0, y1, x1 = region.bbox
            area = region.convex_image
            values = source[y0:y1, x0:x1][area]
            positive = values.sum(axis=0) / float(area.sum()) > 0.5
            target = result[y0:y1, x0:x1, channels]
            for channel in np.flatnonzero(positive):
                target[..., channel][area] = 1
    resized = cv2.resize(result, (512, 512), interpolation=cv2.INTER_NEAREST)
    return resized.transpose(2, 0, 1)


def counts(mask):
    return mask.reshape(CHANNELS, 64, 8, 64, 8).sum(axis=(2, 4)).reshape(CHANNELS, -1)


def score(dataset):
    # Verify the frozen release before deserializing its COMET labels.
    verify_dataset(dataset)
    per_marker = {channel: [] for channel in MARKERS}
    with ZipFile(dataset) as archive:
        for stem, _, labels in samples(archive):
            prediction = np.load(OUTPUT / "predictions" / f"{stem}_he.npy")
            predicted = counts(prediction)
            target = counts(target_mask(archive.read(labels)))
            for channel in MARKERS:
                x, y = predicted[channel], target[channel]
                if np.ptp(x) and np.ptp(y):
                    r = pearsonr(x, y).statistic
                    if np.isfinite(r):
                        per_marker[channel].append(r)
    correlations = [r for values in per_marker.values() for r in values]
    if not correlations:
        raise RuntimeError("No finite patch–marker correlations")
    metrics = {
        "pearson": float(np.mean(correlations)),
        "finite_pairs": len(correlations),
        "total_pairs": 50 * len(MARKERS),
    }
    (OUTPUT / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(f"Mean Pearson r {metrics['pearson']:.8f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "score"])
    stage = parser.parse_args().stage
    {"prepare": prepare, "score": score}[stage](OUTPUT / "sample_test_data.zip")
