"""Render MVSplat views with a 910B encoder and the PyTorch tile rasterizer."""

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
from src.model.encoder.encoder_costvolume import EncoderCostVolume
from torch.utils.data import DataLoader

from tianyi.models.mvsplat import infer
from tianyi.platforms.Ascend_910B.device import use_fp32


def load_config(dataset, index):
    with initialize_config_dir(
        version_base=None, config_dir=str(infer.SOURCE / "config")
    ):
        config = compose(
            config_name="main",
            overrides=[
                "+experiment=dtu",
                "mode=test",
                "dataset/view_sampler=evaluation",
                "dataset.test_times_per_scene=1",
                "data_loader.test.num_workers=0",
                "test.compute_scores=false",
                "test.save_image=true",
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


def load_encoder(config):
    settings = json.loads(Path(infer.__file__).with_name("config.json").read_text())
    path = hf_hub_download(**settings["checkpoint"])
    state = torch.load(path, map_location="cpu", weights_only=True)["state_dict"]
    encoder = EncoderCostVolume(config.model.encoder)
    encoder.load_state_dict({k.removeprefix("encoder."): v for k, v in state.items()})
    return encoder.eval()


@torch.no_grad()
def render(dataset, output, index=infer.AUTHOR_INDEX):
    use_fp32()
    config, data = load_config(dataset, index)
    torch.manual_seed(config.seed)
    encoder = load_encoder(config).to("npu:0")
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
        gaussians = encoder(context, 0, deterministic=False)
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


if __name__ == "__main__":
    infer.main(render)
