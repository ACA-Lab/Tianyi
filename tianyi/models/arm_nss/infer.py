"""Restore an ordered NSS frame sequence with the Arm Model Gym checkpoint."""

import argparse
import json
from pathlib import Path

# Import the NSS modules to populate Model Gym's dataset and model registries.
import ng_model_gym.usecases.nss.data.dataset  # noqa: F401
import ng_model_gym.usecases.nss.model.model_v1  # noqa: F401
import torch
from huggingface_hub import hf_hub_download
from ng_model_gym.core.config.config_model import ConfigModel
from ng_model_gym.core.data.data_utils import DataLoaderMode, move_to_device
from ng_model_gym.core.data.dataloader import get_dataloader
from ng_model_gym.core.model.checkpoint_loader import load_checkpoint
from ng_model_gym.core.utils.enum_definitions import TrainEvalMode
from ng_model_gym.core.utils.torch_utils import fix_randomness
from torchvision.utils import save_image

CONFIG = Path(__file__).with_name("config.json")


def load_config(path, dataset):
    config = json.loads(path.read_text())
    config["dataset"]["path"]["test"] = dataset
    params = ConfigModel.model_validate(config)
    params.model_train_eval_mode = TrainEvalMode.FP32
    return params


def download_checkpoint():
    return Path(
        hf_hub_download(
            "Arm/neural-super-sampling",
            "nss_v1_0_1_high_fp32.pt",
            revision="3dd6c4f054827a3d018330d5dfcd0b92e7d37974",
        )
    )


@torch.no_grad()
def restore_frames(params, *, device="cuda"):
    checkpoint = download_checkpoint()
    fix_randomness(params.train.seed)
    model = load_checkpoint(checkpoint, params, torch.device(device)).eval()
    loader = get_dataloader(
        params,
        num_workers=params.dataset.num_workers,
        prefetch_factor=params.dataset.prefetch_factor,
        loader_mode=DataLoaderMode.TEST,
    )
    model.on_evaluation_start()
    for inputs, target in loader:
        inputs, target = model.on_before_batch_transfer((inputs, target))
        inputs, target = model.on_after_batch_transfer(
            (move_to_device(inputs, model.device), move_to_device(target, model.device))
        )
        yield model(inputs)["output"], target, inputs["seq"]


def write_frame(output, index, prediction):
    save_image(prediction[0], output / f"frame_{index:04d}_pred.png")


def main(*, device="cuda"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-dir", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output-dir", type=Path, default=Path("/outputs/predicted"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    params = load_config(args.config, args.test_dir)
    for index, (prediction, _, _) in enumerate(restore_frames(params, device=device)):
        write_frame(args.output_dir, index, prediction)


if __name__ == "__main__":
    main()
