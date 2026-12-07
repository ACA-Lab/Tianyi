"""Run the author's MVSplat test steps on MLU590."""

import sys
from pathlib import Path

import torch
from hydra import compose, initialize_config_dir
from jaxtyping import install_import_hook


def test(overrides, source=Path("/opt/tianyi/mvsplat"), *, matmul_tf32=True):
    import torch_mlu  # noqa: F401
    from e3nn.o3 import _wigner

    with install_import_hook(("src",), ("beartype", "beartype")):
        from src.config import load_typed_root_config
        from src.dataset.data_module import DataModule
        from src.global_cfg import set_cfg
        from src.loss import get_losses
        from src.misc.step_tracker import StepTracker
        from src.model.decoder import get_decoder
        from src.model.encoder import get_encoder
        from src.model.model_wrapper import ModelWrapper

    with initialize_config_dir(config_dir=str(source / "config"), version_base=None):
        raw_config = compose(config_name="main", overrides=overrides)
    config = load_typed_root_config(raw_config)
    set_cfg(raw_config)
    torch.manual_seed(raw_config.seed)
    torch.set_float32_matmul_precision("high" if matmul_tf32 else "highest")
    torch.backends.mlu.matmul.allow_tf32 = matmul_tf32
    torch.backends.mlu.custom.allow_tf32 = matmul_tf32
    torch.backends.cnnl.allow_tf32 = True
    device = torch.device("mlu:0")
    torch.mlu.set_device(device)

    cpu_generators = _wigner.so3_generators

    def so3_generators(degree):
        # e3nn constructs the generators through a complex128 intermediate.
        device = torch.get_default_device()
        with torch.device("cpu"):
            generators = cpu_generators(degree)
        return generators.to(device)

    _wigner.so3_generators = so3_generators
    encoder, visualizer = get_encoder(config.model.encoder)
    tracker = StepTracker()
    model = ModelWrapper(
        config.optimizer,
        config.test,
        config.train,
        encoder,
        visualizer,
        get_decoder(config.model.decoder, config.dataset),
        get_losses(config.loss),
        tracker,
    )
    checkpoint = torch.load(
        config.checkpointing.load, map_location="cpu", weights_only=False
    )
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    model.to(device).eval()

    dataset = DataModule(config.dataset, config.data_loader, tracker)
    with torch.inference_mode():
        for index, batch in enumerate(dataset.test_dataloader()):
            batch = model._on_before_batch_transfer(batch, dataloader_idx=0)
            batch = model._apply_batch_transfer_handler(
                batch, device=device, dataloader_idx=0
            )
            model.test_step(batch, index)


if __name__ == "__main__":
    test(sys.argv[1:])
