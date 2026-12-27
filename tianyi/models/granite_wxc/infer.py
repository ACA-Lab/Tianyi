"""Downscale a GDPS wind forecast with the Granite WxC ECCC UNET."""

import argparse
import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from granitewxc.datasets.eccc import EcccHrdpsGdpsDataset
from granitewxc.models.model import get_finetune_model_UNET
from granitewxc.utils.config import get_config
from huggingface_hub import hf_hub_download, snapshot_download

REPO_ID = "ibm-granite/granite-geospatial-wxc-downscaling"
REVISION = "7153a0260c482bdceb3b6edcae731321a04c8f3d"


def model_assets():
    snapshot = snapshot_download(
        REPO_ID,
        revision=REVISION,
        allow_patterns=[
            "ECCC/data_sample/hrdps/static_hrdps.nc",
            "ECCC/configs/config_UNET.yaml",
            "ECCC/weights/best_rmse_UNET.pt",
            "ECCC/scalers/*.pt",
            "ECCC/data_sample/gdps_regridded/static_regridded_gdps.nc",
        ],
    )
    return Path(snapshot) / "ECCC"


def load_pipeline(assets, device="cuda"):
    torch.set_num_threads(4)
    config = get_config(str(assets / "configs/config_UNET.yaml"))
    for scaler in (assets / "scalers").glob("*.pt"):
        setattr(config.model, scaler.stem, str(scaler))
    model = get_finetune_model_UNET(config)
    checkpoint = torch.load(
        assets / "weights/best_rmse_UNET.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    return model.to(device).eval(), config.data


def input_dataset(assets, config, pairs, directory):
    index = directory / "gdps.json"
    index.write_text(
        json.dumps({i: [str(gdps), str(hrdps)] for i, (gdps, hrdps) in pairs.items()})
    )
    static = directory / "static.json"
    static.write_text(
        json.dumps(
            {
                "static_hrdps": str(assets / "data_sample/hrdps/static_hrdps.nc"),
                "static_regridded_gdps": str(
                    assets / "data_sample/gdps_regridded/static_regridded_gdps.nc"
                ),
            }
        )
    )
    return EcccHrdpsGdpsDataset(
        json_file_path=str(index),
        json_static_var_path=str(static),
        surface_vars=config.input_surface_vars,
        vertical_pres_vars=config.vertical_pres_vars,
        vertical_level1_vars=config.vertical_level1_vars,
        vertical_level2_vars=config.vertical_level2_vars,
        other_vars=config.other,
        static_vars=config.input_static_surface_vars,
        downsample_factor=config.downsample_factor,
        output_vars=config.output_vars,
        n_random_windows=config.n_random_windows,
        crop_factor=config.crop_factor,
        test=True,
    )


@torch.inference_mode()
def predict(model, sample, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = next(model.parameters()).device
    batch = {
        key: value.unsqueeze(0).to(device, non_blocking=True)
        for key, value in sample.items()
        if key != "y"
    }
    with torch.autocast(device.type, dtype=torch.bfloat16):
        prediction = model(batch)
    return prediction[0].float().cpu().numpy()


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="GDPS NetCDF file")
    parser.add_argument("--output", type=Path, required=True, help="Output .npy path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assets = model_assets()
    model, config = load_pipeline(assets, device)
    grid = hf_hub_download(
        REPO_ID, "ECCC/data_sample/hrdps/2022073100_020.nc", revision=REVISION
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        dataset = input_dataset(
            assets, config, {0: (args.input.resolve(), grid)}, Path(directory)
        )
        prediction = predict(model, dataset[0], args.seed)
    np.save(args.output, prediction, allow_pickle=False)


if __name__ == "__main__":
    main()
