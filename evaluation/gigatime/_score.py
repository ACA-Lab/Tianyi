"""Score binary marker predictions against the paired COMET cell regions."""

import gzip
import json
import pickle
from pathlib import Path

import cv2
import numpy as np
from scipy.stats import pearsonr
from skimage.measure import label, regionprops

from evaluation.gigatime.evaluate import image_members, verified_archive
from tianyi.models.gigatime.channels import CHANNELS


def target_masks(payload):
    # The complete author archive is authenticated before loading its pickled labels.
    data = pickle.loads(gzip.decompress(payload))
    masks = np.unpackbits(data["comet_array_binary"], axis=-1)
    masks = masks[..., : data["original_last_dim"]].reshape(data["original_shape"])
    output = np.zeros_like(masks)
    for channels, labels in (
        (slice(0, 3), data["labels_dapi"]),
        (slice(3, None), data["labels_dapi_expanded"]),
    ):
        source = masks[..., channels] * (labels != 0)[..., None]
        target = output[..., channels]
        for region in regionprops(label(labels)):
            top, left, bottom, right = region.bbox
            inside = region.convex_image
            values = source[top:bottom, left:right][inside]
            target[top:bottom, left:right][inside] |= values.mean(axis=0) > 0.5
    resized = cv2.resize(output, (512, 512), interpolation=cv2.INTER_NEAREST)
    return resized.transpose(2, 0, 1)


def count_blocks(masks):
    return (
        masks.reshape(len(CHANNELS), 64, 8, 64, 8)
        .sum(axis=(2, 4))
        .reshape(len(CHANNELS), -1)
    )


def score(output):
    rows = []
    with verified_archive(output / "sample_test_data.zip") as archive:
        for name in image_members(archive):
            source = Path(name)
            target_path = (
                name.removesuffix("_he.png") + "_comet_binary_thres_labels.pkl.gz"
            )
            target = count_blocks(target_masks(archive.read(target_path)))
            pred = count_blocks(np.load(output / "predictions" / f"{source.stem}.npy"))
            values = {
                name: float(pearsonr(x, y).statistic)
                if np.ptp(x) and np.ptp(y)
                else None
                for name, x, y in zip(CHANNELS, pred, target, strict=True)
            }
            rows.append({"sample": source.stem, "pearson": values})

    per_channel = {
        name: [row["pearson"][name] for row in rows if row["pearson"][name] is not None]
        for name in CHANNELS
    }
    foreground = [
        value
        for name, scores in per_channel.items()
        if name not in {"TRITC", "Cy5"}
        for value in scores
    ]
    all_channels = [value for scores in per_channel.values() for value in scores]
    result = {
        "sample_count": len(rows),
        "candidate_nonbackground_pairs": len(rows) * (len(CHANNELS) - 2),
        "finite_nonbackground_pairs": len(foreground),
        "undefined_nonbackground_pairs": len(rows) * (len(CHANNELS) - 2)
        - len(foreground),
        "finite_pair_mean_pearson_all_channels": float(np.mean(all_channels))
        if all_channels
        else None,
        "finite_pair_mean_pearson_8x8_block_counts_nonbackground": float(
            np.mean(foreground)
        )
        if foreground
        else None,
        "per_channel": {
            name: {
                "finite_pairs": len(values),
                "pearson_mean": float(np.mean(values)) if values else None,
            }
            for name, values in per_channel.items()
        },
        "per_sample": rows,
    }
    (output / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    score(Path("/outputs"))
