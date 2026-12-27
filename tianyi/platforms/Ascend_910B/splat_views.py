"""Load indexed views and decode the Gaussian fields predicted by MVSplat and pixelSplat."""

import json
from pathlib import Path

import torch
from huggingface_hub import hf_hub_download
from hydra import compose, initialize_config_dir
from PIL import Image
from src.dataset import get_dataset
from src.dataset.dataset_re10k import DatasetRE10kCfg
from src.dataset.view_sampler import ViewSamplerEvaluationCfg
from src.global_cfg import set_cfg
from src.model.decoder import get_decoder
from torch.utils.data import DataLoader


def load_config(source, dataset, index, experiment, *overrides):
    with initialize_config_dir(version_base=None, config_dir=str(source / "config")):
        config = compose(
            config_name="main",
            overrides=[
                f"+experiment={experiment}",
                "mode=test",
                "dataset/view_sampler=evaluation",
                "data_loader.test.num_workers=0",
                *overrides,
            ],
        )
    set_cfg(config)
    sampler = ViewSamplerEvaluationCfg(
        **{**config.dataset.view_sampler, "index_path": index}
    )
    data = DatasetRE10kCfg(
        **{**config.dataset, "roots": [dataset], "view_sampler": sampler}
    )
    return config, data


def load_checkpoint(launcher):
    settings = json.loads(Path(launcher.__file__).with_name("config.json").read_text())
    path = hf_hub_download(**settings["checkpoint"])
    return torch.load(path, map_location="cpu", weights_only=True)


def render_views(config, data, encoder, step, output):
    encoder.eval().to("npu:0")
    encoder.gaussian_adapter.cpu()
    decoder = get_decoder(config.model.decoder, data).eval()
    loader = DataLoader(
        get_dataset(data, "test", None),
        batch_size=config.data_loader.test.batch_size,
        num_workers=config.data_loader.test.num_workers,
        generator=torch.Generator().manual_seed(config.data_loader.test.seed),
    )
    directory = output / config.wandb.name
    for batch in loader:
        batch = encoder.get_data_shim()(batch)
        context = {key: value.to("npu:0") for key, value in batch["context"].items()}
        gaussians = encoder(context, step, deterministic=False)
        target = batch["target"]
        colors = decoder(
            gaussians,
            target["extrinsics"],
            target["intrinsics"],
            target["near"],
            target["far"],
            tuple(data.image_shape),
        ).color[0]
        folder = directory / batch["scene"][0] / "color"
        folder.mkdir(parents=True, exist_ok=True)
        for view, rgb in zip(target["index"][0], colors, strict=True):
            pixels = (rgb.clamp(0, 1) * 255).byte().permute(1, 2, 0).numpy()
            Image.fromarray(pixels).save(folder / f"{int(view):06d}.png")
    return directory
