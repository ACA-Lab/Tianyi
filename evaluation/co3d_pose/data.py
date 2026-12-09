"""Load the eight original JPEGs and camera annotations for each CO3D scene."""

import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download


def opencv_extrinsic(annotation):
    view = annotation["viewpoint"]
    rotation = np.array(view["R"]).T.copy()
    translation = np.array(view["T"])[:, None]
    camera = np.concatenate([rotation, translation], axis=1)
    camera[:2] *= -1
    return camera


def scenes(output, limit=None, *, materialize_images=True):
    selection = json.loads(Path(__file__).with_name("scenes.json").read_text())
    selected = dict(list(selection.items())[:limit])
    columns = [f"image_{i}" for i in range(8)] if materialize_images else []
    prepared = {}
    for shard in sorted(set(selected.values())):
        filename = f"test-{shard:05d}-of-00007.parquet"
        path = hf_hub_download(
            "Caesarrr/co3d_parquet",
            filename,
            repo_type="dataset",
            revision="387c4361b46213888fc97a48d97d77bdbe5373e9",
        )
        names = [name for name, index in selected.items() if index == shard]
        table = pq.read_table(
            path,
            columns=["sequence_name", "frame_annotations_json", *columns],
            filters=[("sequence_name", "in", names)],
        )
        for row in table.to_pylist():
            name = row["sequence_name"]
            folder = output / "images" / name
            paths = []
            if materialize_images:
                folder.mkdir(parents=True, exist_ok=True)
            for key in columns:
                target = folder / f"{key}.jpg"
                target.write_bytes(row[key]["bytes"])
                paths.append(target)
            prepared[name] = paths, json.loads(row["frame_annotations_json"])
    for name in selected:
        paths, annotations = prepared[name]
        yield name, paths, annotations
