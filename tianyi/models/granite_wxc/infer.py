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
from huggingface_hub import snapshot_download

REPO_ID = "ibm-granite/granite-geospatial-wxc-downscaling"
REVISION = "7153a0260c482bdceb3b6edcae731321a04c8f3d"


def model_assets():
    snapshot = snapshot_download(
        REPO_ID,
        revision=REVISION,
        allow_patterns=[
            "ECCC/configs/config_UNET.yaml",
            "ECCC/weights/best_rmse_UNET.pt",
            "ECCC/scalers/*.pt",
            "ECCC/data_sample/gdps_regridded/static_regridded_gdps.nc",
        ],
    )
    return Path(snapshot) / "ECCC"


def load_pipeline(assets):
    torch.set_num_threads(4)
    config = get_config(str(assets / "configs/config_UNET.yaml"))
    for field, value in vars(config.model).items():
        if isinstance(value, str) and "/scalers/" in value:
            setattr(config.model, field, str(assets / "scalers" / Path(value).name))
    model = get_finetune_model_UNET(config)
    checkpoint = torch.load(
        assets / "weights/best_rmse_UNET.pt",
        map_location="cpu",
        weights_only=True,
        mmap=True,
    )
    model.load_state_dict(checkpoint["model"], strict=True)
    del checkpoint
    return model.cuda().eval(), config.data


def input_dataset(assets, config, inputs, directory):
    index = directory / "gdps.json"
    index.write_text(json.dumps({i: [str(path)] for i, path in inputs.items()}))
    static = directory / "static.json"
    static.write_text(
        json.dumps(
            {
                "static_regridded_gdps": str(
                    assets / "data_sample/gdps_regridded/static_regridded_gdps.nc"
                )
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
        test=True,
    )


@torch.inference_mode()
def predict(model, dataset, position, seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    batch = {
        key: value.unsqueeze(0).cuda()
        for key, value in dataset.read_gdps_input(position).items()
    }
    with torch.autocast("cuda", dtype=torch.bfloat16):
        prediction = model(batch)
    return prediction[0].float().cpu().numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="GDPS NetCDF file")
    parser.add_argument("--output", type=Path, required=True, help="Output .npy path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    assets = model_assets()
    model, config = load_pipeline(assets)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as directory:
        dataset = input_dataset(
            assets, config, {0: args.input.resolve()}, Path(directory)
        )
        prediction = predict(model, dataset, 0, args.seed)
    np.save(args.output, prediction, allow_pickle=False)


if __name__ == "__main__":
    main()
