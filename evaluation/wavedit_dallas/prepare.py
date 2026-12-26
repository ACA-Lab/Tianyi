"""Download, skull-strip and register the frozen Dallas reference cohort."""

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlretrieve

import ants
import nibabel as nib
import numpy as np

SUBJECTS = Path(__file__).with_name("subjects.json")
DALLAS = "https://s3.amazonaws.com/openneuro.org/ds004856"
MNI = "https://ndownloader.figshare.com/files/28726500"
SYNTHSTRIP = (
    "https://surfer.nmr.mgh.harvard.edu/docs/synthstrip/requirements/synthstrip.1.pt"
)
SYNTHSTRIP_SCRIPT = "/opt/tianyi/wavedit/synthstrip/mri_synthstrip.py"


def fetch(url, path, digest):
    candidate = path
    if not path.exists():
        candidate = path.with_name(path.name + ".part")
        urlretrieve(url, candidate)
    if hashlib.sha256(candidate.read_bytes()).hexdigest() != digest:
        raise ValueError(f"{path.name} differs from the frozen input")
    if candidate != path:
        candidate.replace(path)
    return path


def register(path, fixed, output, subject):
    moving = ants.image_read(str(path))
    mask = ants.threshold_image(moving, 0.001, 1e12, 1, 0)
    corrected = ants.n4_bias_field_correction(
        moving,
        mask=mask,
        shrink_factor=4,
        convergence={"iters": [30, 30, 20, 10], "tol": 1e-6},
    )
    # Reuse the fitted affine from the scored reference cohort.
    transform = ants.create_ants_transform(
        transform_type="AffineTransform",
        precision="float",
        dimension=3,
        parameters=subject["affine_parameters"],
        fixed_parameters=subject["affine_fixed_parameters"],
    )
    affine = output / "affine.mat"
    ants.write_transform(transform, str(affine))
    result = ants.apply_transforms(
        fixed=fixed,
        moving=corrected,
        transformlist=[str(affine)],
        singleprecision=True,
    )
    raw = output / "warped.nii.gz"
    ants.image_write(result, str(raw))
    image = nib.load(raw)
    data = image.get_fdata(dtype=np.float32)
    lo, hi = np.percentile(data, [0.5, 99.5])
    scaled = np.clip((data - lo) / (hi - lo), 0, 1).astype(np.float32)
    return nib.Nifti1Image(scaled, image.affine, image.header)


def main():
    output = Path("/outputs/reference")
    output.mkdir(exist_ok=True)
    template = fetch(
        MNI,
        output / "mni_template.nii.gz",
        "fc3b241dd4e6b187e1d85eb4da688cf823dc1c950c1a8ed28eab446e33cba64d",
    )
    weights = fetch(
        SYNTHSTRIP,
        output / "synthstrip.1.pt",
        "37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33",
    )
    fixed = ants.image_read(str(template))
    for row in json.loads(SUBJECTS.read_text()):
        sid = row["participant"]
        work = output / sid
        work.mkdir(exist_ok=True)
        name = f"{sid}_ses-wave1_acq-MPRAGE_run-1_T1w.nii.gz"
        query = urlencode({"versionId": row["s3_version_id"]})
        source = fetch(
            f"{DALLAS}/{sid}/ses-wave1/anat/{name}?{query}", work / name, row["sha256"]
        )
        stripped = work / "brain.nii.gz"
        subprocess.run(
            [
                sys.executable,
                SYNTHSTRIP_SCRIPT,
                "-i",
                source,
                "-o",
                stripped,
                "-t",
                "4",
                "--model",
                weights,
            ],
            check=True,
        )
        nib.save(
            register(stripped, fixed, work, row),
            output / f"{sid}_mni_normalized.nii.gz",
        )


if __name__ == "__main__":
    main()
