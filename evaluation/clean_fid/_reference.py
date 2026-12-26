"""Materialize the frozen real-image references for Clean-FID."""

import hashlib
import io
import json
import pickle
import shutil
import tarfile
import zipfile
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from PIL import Image, ImageOps

CIFAR_URL = "https://cave.cs.toronto.edu/kriz/cifar-10-python.tar.gz"
CIFAR_SHA256 = "6d958be074577803d12ecdefd02955f39262c83c16fe9348329d7fe0b5c001ce"
LSUN_REVISION = "1ee52c98c617f4222220fb124d761bef00ae5fbc"


def cifar_test_batch():
    archive = Path(torch.hub.get_dir()) / "datasets" / Path(CIFAR_URL).name
    if not archive.exists():
        archive.parent.mkdir(exist_ok=True, parents=True)
        torch.hub.download_url_to_file(
            CIFAR_URL, str(archive), hash_prefix=CIFAR_SHA256
        )
    # The published batch is a Python pickle. Authenticate the complete tar before decoding it.
    with archive.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    if digest.hexdigest() != CIFAR_SHA256:
        raise ValueError("CIFAR-10 archive differs from the official distribution")
    with tarfile.open(archive) as source:
        return pickle.load(
            source.extractfile("cifar-10-batches-py/test_batch"), encoding="bytes"
        )


def cifar_class_test(directory, protocol):
    class_index = protocol.get("class_index")
    batch = cifar_test_batch()
    count = 0
    for index, (flat, label) in enumerate(zip(batch[b"data"], batch[b"labels"])):
        if class_index is not None and label != class_index:
            continue
        rgb = np.asarray(flat, dtype=np.uint8).reshape(3, 32, 32).transpose(1, 2, 0)
        Image.fromarray(rgb).save(directory / f"{index:05d}.png")
        count += 1
    return count


def cifar_test(directory):
    batch = cifar_test_batch()
    counts = [0] * 10
    for i, (flat, label) in enumerate(zip(batch[b"data"], batch[b"labels"])):
        if counts[label] < 100:
            pixels = (
                np.asarray(flat, dtype=np.uint8).reshape(3, 32, 32).transpose(1, 2, 0)
            )
            Image.fromarray(pixels).save(directory / f"class-{label}-test-{i:05d}.png")
            counts[label] += 1
    return sum(counts)


def lsun_validation(directory, category, working):
    import lmdb

    archive = hf_hub_download(
        "RichardErkhov/LSUN",
        f"scenes/{category}_val_lmdb.zip",
        revision=LSUN_REVISION,
        repo_type="dataset",
    )
    with zipfile.ZipFile(archive) as source:
        (member,) = [
            item for item in source.namelist() if item.rsplit("/", 1)[-1] == "data.mdb"
        ]
        database = working / "data.mdb"
        with source.open(member) as file, database.open("wb") as output:
            shutil.copyfileobj(file, output)
    prefix = "church" if category == "church_outdoor" else category
    count = 0
    with (
        lmdb.open(str(database), subdir=False, readonly=True, lock=False) as env,
        env.begin() as transaction,
    ):
        for key, image in transaction.cursor():
            if key != b"num-samples":
                (directory / f"{prefix}_val_{count:04d}.jpg").write_bytes(image)
                count += 1
    return count


def pokemon_artwork(directory):
    revision = "1b3b7c0a538dd2226ae08d0d2f8955125075bbd4"
    base = f"https://raw.githubusercontent.com/PokeAPI/sprites/{revision}/sprites/pokemon/other/official-artwork"
    cache = (
        Path(torch.hub.get_dir()) / "datasets" / "pokeapi-official-artwork" / revision
    )
    cache.mkdir(parents=True, exist_ok=True)
    for number in range(1, 152):
        path = cache / f"{number}.png"
        if not path.exists():
            torch.hub.download_url_to_file(f"{base}/{number}.png", str(path))
        with Image.open(path) as source:
            image = source.convert("RGBA")
        white = Image.new("RGBA", image.size, (255, 255, 255, 255))
        rgb = Image.alpha_composite(white, image).convert("RGB")
        rgb.resize((64, 64), Image.Resampling.BICUBIC).save(
            directory / f"{number:03d}.png"
        )
    return 151


def pixel_art_backgrounds(directory):
    manifest = Path(__file__).with_name("pixel_art_backgrounds.json")
    rows = json.loads(manifest.read_text())
    for row in rows:
        with urlopen(row["url"], timeout=30) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != row["sha256"]:
            raise ValueError(f"Reference image changed: {row['url']}")
        with Image.open(io.BytesIO(data)) as image:
            rgb = image.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)
            rgb.save(directory / row["name"])
    return len(rows)


def anime_faces_zip(directory, count):
    path = hf_hub_download(
        "huggan/anime-faces",
        "data.zip",
        repo_type="dataset",
        revision="67ebcf8c69b45feb3883d695f04227078a6c9da9",
    )

    def rank(member):
        key = "M000844-anime-face-reference-v1:" + Path(member).name
        return hashlib.sha256(key.encode()).digest()

    with zipfile.ZipFile(path) as archive:
        members = sorted(
            (
                name
                for name in archive.namelist()
                if name.rpartition("/")[0] == "data" and name.endswith(".png")
            ),
            key=rank,
        )[:count]
        for index, name in enumerate(members):
            (directory / f"{index:04d}.png").write_bytes(archive.read(name))
    return len(members)


def few_shot_anime_faces(directory, size):
    manifest = Path(__file__).with_name("few_shot_anime_face.sha256")
    digests = manifest.read_text().splitlines()
    query = {
        "dataset": "huggan/few-shot-anime-face",
        "revision": "07ca20da8baf5a0e04029236a7d9de706e05966b",
        "config": "default",
        "split": "train",
    }
    endpoint = "https://datasets-server.huggingface.co/rows"
    for offset in range(0, len(digests), 100):
        expected = digests[offset : offset + 100]
        params = urlencode({**query, "offset": offset, "length": len(expected)})
        with urlopen(f"{endpoint}?{params}", timeout=30) as response:
            rows = json.load(response)["rows"]
        for entry, digest in zip(rows, expected, strict=True):
            with urlopen(entry["row"]["image"]["src"], timeout=30) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"Reference JPEG changed at row {entry['row_idx']}")
            with Image.open(io.BytesIO(data)) as image:
                rgb = image.convert("RGB").resize(
                    (size, size), Image.Resampling.LANCZOS
                )
                rgb.save(directory / f"{entry['row_idx']:03d}.png")
    return len(digests)


def hf_parquet_rgb(directory, source, size):
    import pyarrow.parquet as pq

    images = pq.read_table(hf_hub_download(**source), columns=["image"])["image"]
    for position, row in enumerate(images.to_pylist()):
        with Image.open(io.BytesIO(row["bytes"])) as image:
            rgb = image.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)
            rgb.save(directory / f"{position:03d}.png")
    return len(images)


def golden_retriever_256(directory):
    from evaluation.imagenet_class_fid.reference import write_references

    return write_references(directory, "golden_retriever_256.csv")


def golden_retriever(directory, source):
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    parquet = pq.ParquetFile(hf_hub_download(**source))
    first_row = count = 0
    for batch in parquet.iter_batches(columns=["label", "image"], batch_size=512):
        indices = pc.indices_nonzero(pc.equal(batch.column(0), 207)).to_pylist()
        for i in indices:
            jpeg = batch.column(1)[i].as_py()["bytes"]
            (directory / f"val-row-{first_row + i:05d}.jpg").write_bytes(jpeg)
        count += len(indices)
        first_row += batch.num_rows
    return count


def shoe_photos(directory):
    import pyarrow.parquet as pq

    archive = hf_hub_download(
        "XuVV/ut-zappos-rl",
        "data/test-00000-of-00001.parquet",
        revision="7b5a3aa97aa46d1b88cf94f244f8bb2d8eac7400",
        repo_type="dataset",
    )
    photos = pq.read_table(archive, columns=["images"])["images"]
    rows = Path(__file__).with_name("ut_zappos_rows.txt").read_text().splitlines()
    for source_row in map(int, rows):
        content = photos[source_row].as_py()[0]["bytes"]
        with Image.open(io.BytesIO(content)) as image:
            rgb = image.convert("RGB").resize((128, 128), Image.Resampling.BICUBIC)
            rgb.save(directory / f"test-{source_row:05d}.png")
    return len(rows)


def architecture_photos(directory):
    paths = Path(__file__).with_name("architecture_images.txt").read_text().splitlines()
    for position, name in enumerate(paths):
        source = hf_hub_download(
            "0xgr3y/arch-building-dataset",
            name,
            revision="649a1ae49e5859742fa10776ca8e34e62e0489b2",
            repo_type="dataset",
        )
        with Image.open(source) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            rgb.resize((32, 32), Image.Resampling.BICUBIC).save(
                directory / f"{position:04d}.png"
            )
    return len(paths)


def celeba_hq_faces(directory):
    import pyarrow.parquet as pq

    archive = hf_hub_download(
        "eurecom-ds/celeba_hq_mask",
        "data/test-00000-of-00002.parquet",
        revision="f0eca23d9462ad3549451f559805d13d15a679cd",
        repo_type="dataset",
    )
    images = pq.read_table(archive, columns=["image"])["image"].slice(0, 500)
    for position, source in enumerate(images.to_pylist()):
        with Image.open(io.BytesIO(source["bytes"])) as image:
            rgb = ImageOps.exif_transpose(image).convert("RGB")
            rgb.resize((64, 64), Image.Resampling.BICUBIC).save(
                directory / f"{position:04d}.png"
            )
    return len(images)
