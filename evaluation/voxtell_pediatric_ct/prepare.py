"""Download the fixed IDC CT and RTSTRUCT and convert both to a common NIfTI grid."""

import csv
import hashlib
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from urllib.request import urlopen

import nibabel as nib
import numpy as np
from rt_utils import RTStructBuilder

SOURCE = "https://idc-open-data.s3.amazonaws.com"
ORGAN_FILES = {"Liver": "liver.nii.gz", "Kidney Right": "kidney_right.nii.gz"}


def download_instance(root, record):
    target = root / record["role"] / record["filename"]
    if target.exists():
        payload = target.read_bytes()
    else:
        url = f"{SOURCE}/{record['series']}/{target.name}"
        with urlopen(url, timeout=60) as response:
            payload = response.read()
    if hashlib.sha256(payload).hexdigest() != record["sha256"]:
        raise ValueError(f"Unexpected IDC DICOM content: {target.name}")
    if not target.exists():
        target.write_bytes(payload)
    return target


def convert(ct_directory, structure_file, output):
    structure = RTStructBuilder.create_from(str(ct_directory), str(structure_file))
    slices = structure.series_data
    orientation = np.asarray(slices[0].ImageOrientationPatient, dtype=float)
    spacing = np.asarray(slices[0].PixelSpacing, dtype=float)
    positions = np.asarray(
        [image.ImagePositionPatient for image in slices], dtype=float
    )
    delta = (positions[-1] - positions[0]) / (len(positions) - 1)
    if not np.allclose(np.diff(positions, axis=0), delta, atol=0.05):
        raise ValueError("IDC CT slices do not form a regular grid")

    affine = np.eye(4)
    affine[:3, 0] = orientation[3:] * spacing[0]
    affine[:3, 1] = orientation[:3] * spacing[1]
    affine[:3, 2] = delta
    affine[:3, 3] = positions[0]
    affine = np.diag([-1, -1, 1, 1]) @ affine

    volume = np.stack(
        [
            image.pixel_array.astype(np.float32) * float(image.get("RescaleSlope", 1))
            + float(image.get("RescaleIntercept", 0))
            for image in slices
        ],
        axis=2,
    )
    output.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(volume, affine), output / "ct.nii.gz")
    for name, filename in ORGAN_FILES.items():
        mask = structure.get_roi_mask_by_name(name).astype(np.uint8)
        if mask.shape != volume.shape or not mask.any():
            raise ValueError(f"Invalid reference mask for {name}")
        nib.save(nib.Nifti1Image(mask, affine), output / filename)


def main():
    output = Path("/outputs")
    inputs = output / "dicom"
    with Path(__file__).with_name("files.csv").open(newline="") as manifest:
        records = list(csv.DictReader(manifest))
    for role in ("ct", "rtstruct"):
        (inputs / role).mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=8) as pool:
        paths = list(pool.map(partial(download_instance, inputs), records))
    (structure_file,) = [path for path in paths if path.parent.name == "rtstruct"]
    convert(inputs / "ct", structure_file, output / "case")


if __name__ == "__main__":
    main()
