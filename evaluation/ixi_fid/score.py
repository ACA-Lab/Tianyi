"""Score 100 generated T1 volumes against 100 IXI references with 2.5D FID."""

import subprocess
import sys
from pathlib import Path

from evaluation.ixi_fid.evaluate import COUNT
from evaluation.ixi_fid.reference import prepare_reference

SOURCE = Path("/opt/tianyi/nv-generate")


def main():
    root = Path("/outputs")
    generated = root / "generated"
    synthetic = [f"{position:04d}.nii.gz" for position in range(COUNT)]
    if sorted(path.name for path in generated.glob("*.nii.gz")) != synthetic:
        raise ValueError(f"Expected {COUNT} numbered NIfTI volumes in {generated}")

    reference = root / "reference"
    real_filelist = root / "real_filelist.txt"
    synth_filelist = root / "synth_filelist.txt"
    real_filelist.write_text("\n".join(prepare_reference(reference)) + "\n")
    synth_filelist.write_text("\n".join(synthetic) + "\n")

    subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc_per_node=1",
            SOURCE / "scripts/compute_fid_2-5d_ct.py",
            "--model_name",
            "radimagenet_resnet50",
            "--real_dataset_root",
            reference,
            "--real_filelist",
            real_filelist,
            "--real_features_dir",
            "real_features",
            "--synth_dataset_root",
            generated,
            "--synth_filelist",
            synth_filelist,
            "--synth_features_dir",
            "synth_features",
            "--enable_center_slices_ratio",
            "0.4",
            "--enable_padding",
            "True",
            "--enable_center_cropping",
            "True",
            "--enable_resampling_spacing",
            "0.94x0.94x1.36",
            "--target_shape",
            "256x256x128",
            "--ignore_existing",
            "True",
            "--num_images",
            str(COUNT),
            "--output_root",
            root,
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
