"""Download and preprocess the frozen LIDC-IDRI CT series."""

import csv
import hashlib
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import numpy as np
import pydicom
import SimpleITK as sitk
from pydicom.pixels import apply_modality_lut
from scipy import ndimage

from evaluation.conflux_lidc.protocol import VOLUME_SHAPE

MANIFEST = Path(__file__).with_name("series.csv")
SOURCE = "https://idc-open-data.s3.amazonaws.com"


def list_instances(row):
    query = urlencode({"list-type": "2", "prefix": row["prefix"] + "/"})
    with urlopen(f"{SOURCE}/?{query}", timeout=60) as response:
        index = ET.parse(response)
    keys = [key.text for key in index.findall(".//{*}Contents/{*}Key")]
    if len(keys) != int(row["instances"]):
        raise ValueError(f"Unexpected DICOM instance count for {row['series_uid']}")
    return keys


def download_instance(directory, key):
    path = directory / Path(key).name
    with urlopen(f"{SOURCE}/{quote(key)}", timeout=60) as response:
        path.write_bytes(response.read())


def lung_crop(xyz, spacing):
    mask = np.zeros(xyz.shape, dtype=bool)
    neighborhood = np.ones((3, 3), dtype=bool)
    for z in range(xyz.shape[2]):
        labels, _ = ndimage.label(xyz[:, :, z] < -320, structure=neighborhood)
        border = np.unique(
            np.concatenate((labels[0], labels[-1], labels[:, 0], labels[:, -1]))
        )
        counts = np.bincount(labels.ravel())
        counts[0] = 0
        counts[border] = 0
        interior = np.flatnonzero(counts >= 500)
        mask[:, :, z] = np.isin(labels, interior[np.argsort(counts[interior])[-2:]])

    if mask.sum() < 50000:
        raise ValueError("Insufficient internal low-HU voxels for the lung crop")
    coords = np.where(mask)
    margin = np.ceil(8 / np.asarray(spacing)).astype(int)
    start = np.maximum(0, [axis.min() for axis in coords] - margin)
    stop = np.minimum(xyz.shape, [axis.max() + 1 for axis in coords] + margin)
    return xyz[tuple(slice(lo, hi) for lo, hi in zip(start, stop))]


def modality_slice(path):
    dicom = pydicom.dcmread(path)
    values = dicom.pixel_array
    hu = np.asarray(apply_modality_lut(values, dicom), dtype=np.float32)
    padding = dicom.get("PixelPaddingValue")
    if padding is not None:
        lo, hi = sorted((padding, dicom.get("PixelPaddingRangeLimit", padding)))
        hu[(values >= lo) & (values <= hi)] = -1000
    return hu


def preprocess(directory, series_uid, instance_count):
    paths = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(str(directory), series_uid)
    if len(paths) != instance_count:
        raise ValueError(f"Incomplete DICOM series {series_uid}")
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(paths)
    geometry = reader.Execute()
    hu = sitk.GetImageFromArray(np.stack([modality_slice(path) for path in paths]))
    hu.CopyInformation(geometry)
    del geometry

    image = sitk.DICOMOrient(hu, "LPS")
    xyz = sitk.GetArrayFromImage(image).transpose(2, 1, 0)
    crop = lung_crop(xyz, image.GetSpacing())
    scales = [target / source for target, source in zip(VOLUME_SHAPE, crop.shape)]
    volume = ndimage.zoom(crop, scales, order=1, mode="nearest", prefilter=False)
    return np.clip(volume, -1000, 1000) / 1000


def prepare_series(output, entry):
    position, row = entry
    target = output / f"{position:03d}.npy"
    with TemporaryDirectory(prefix="lidc-", dir=output.parent) as temp:
        folder = Path(temp)
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(pool.map(partial(download_instance, folder), list_instances(row)))
        volume = preprocess(folder, row["series_uid"], int(row["instances"]))
    if volume.shape != VOLUME_SHAPE or not np.isfinite(volume).all():
        raise ValueError(f"Invalid reference volume for {row['series_uid']}")
    np.save(target, volume, allow_pickle=False)
    if hashlib.sha256(target.read_bytes()).hexdigest() != row["volume_sha256"]:
        raise ValueError(f"Preprocessed volume differs for {row['series_uid']}")
    print(target, flush=True)


def main():
    with MANIFEST.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    output = Path("/outputs/reference")
    output.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=4) as pool:
        list(pool.map(partial(prepare_series, output), enumerate(rows)))


if __name__ == "__main__":
    main()
