"""Render posed DTU views with MVSplat on MetaX C500."""

import argparse
import json
import sys
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from hydra import compose, initialize_config_dir
from jaxtyping import install_import_hook

from tianyi.models.mvsplat import infer as a100

from . import decoder


@torch.inference_mode()
def render(dataset, output, index=a100.AUTHOR_INDEX, *, device="cuda"):
    sys.modules["diff_gaussian_rasterization"] = decoder
    with install_import_hook(("src",), ("beartype", "beartype")):
        from src.config import load_typed_root_config
        from src.dataset.data_module import DataModule
        from src.global_cfg import set_cfg
        from src.loss import get_losses
        from src.misc.step_tracker import StepTracker
        from src.model.decoder import get_decoder
        from src.model.encoder import get_encoder
        from src.model.model_wrapper import ModelWrapper

    settings = json.loads(Path(a100.__file__).with_name("config.json").read_text())
    checkpoint = hf_hub_download(**settings["checkpoint"])
    with initialize_config_dir(
        version_base=None, config_dir=str(a100.SOURCE / "config")
    ):
        config = compose(
            config_name="main",
            overrides=[
                "+experiment=dtu",
                "mode=test",
                f"checkpointing.load={checkpoint}",
                "dataset/view_sampler=evaluation",
                f"dataset.view_sampler.index_path={index.resolve()}",
                f"dataset.roots=[{dataset.resolve()}]",
                "dataset.test_times_per_scene=1",
                "data_loader.test.batch_size=1",
                "data_loader.test.num_workers=0",
                "test.compute_scores=false",
                "test.save_image=true",
                "test.save_video=false",
                "wandb.mode=disabled",
                f"test.output_path={output.resolve()}",
                f"output_dir={output.resolve()}",
            ],
        )
    cfg = load_typed_root_config(config)
    set_cfg(config)
    torch.manual_seed(config.seed)
    torch.set_float32_matmul_precision("high")
    tracker = StepTracker()
    encoder, visualizer = get_encoder(cfg.model.encoder)
    model = ModelWrapper(
        cfg.optimizer,
        cfg.test,
        cfg.train,
        encoder,
        visualizer,
        get_decoder(cfg.model.decoder, cfg.dataset),
        get_losses(cfg.loss),
        tracker,
    )
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(weights["state_dict"], strict=True)
    device = torch.device(device)
    model.to(device).eval()
    data = DataModule(cfg.dataset, cfg.data_loader, tracker, global_rank=0)
    for position, batch in enumerate(data.test_dataloader()):
        batch = model._on_before_batch_transfer(batch, dataloader_idx=0)
        batch = model._apply_batch_transfer_handler(
            batch, device=device, dataloader_idx=0
        )
        model.test_step(batch, position)
    return output / "dtu/views2"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--index", type=Path, default=a100.AUTHOR_INDEX)
    args = parser.parse_args()
    render(args.dataset, args.output_dir, args.index)


if __name__ == "__main__":
    main()
