"""Run the PixNerDiT EMA denoiser with a fixed-shape NPU graph."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch_npu  # noqa: F401
from src.diffusion.base.guidance import simple_guidance_fn
from src.diffusion.flow_matching.sampling import EulerSampler, ode_step_fn
from src.diffusion.flow_matching.scheduling import LinearScheduler
from src.models.autoencoder.base import fp2uint8
from src.models.autoencoder.pixel import PixelAE
from src.models.conditioner.class_label import LabelConditioner
from src.models.transformer.pixnerd_c2i import PixNerDiT

from tianyi.models.pixnerd_xl_p16.dataset import ClassSeedDataset, save_png
from tianyi.models.pixnerd_xl_p16.infer import prepare


class Denoiser:
    def __init__(self, model):
        self.model = model
        self.graph = None

    def __call__(self, *inputs):
        if self.graph is None:
            self.buffers = [x.clone() for x in inputs]
            for _ in range(3):
                reference = self.model(*inputs)
            self.graph = torch.npu.NPUGraph()
            with torch.npu.graph(self.graph):
                self.output = self.model(*self.buffers)
            self.graph.replay()
            torch.testing.assert_close(
                reference.cpu(), self.output.cpu(), atol=0, rtol=0
            )
        else:
            for target, x in zip(self.buffers, inputs, strict=True):
                if x.shape != target.shape or x.dtype != target.dtype:
                    raise ValueError("PixNerDiT graph inputs changed during sampling")
                target.copy_(x)
            self.graph.replay()
        return self.output


def load_model(checkpoint, spec, device):
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)["state_dict"]
    weights = {
        key.removeprefix("ema_denoiser."): value
        for key, value in state.items()
        if key.startswith("ema_denoiser.")
    }
    with torch.device("meta"):
        model = PixNerDiT(**spec["denoiser"]["init_args"])
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().requires_grad_(False).to(device=device, dtype=torch.float32)


def build_sampler(spec):
    args = spec["diffusion_sampler"]["init_args"].copy()
    for name, factory in (
        ("scheduler", LinearScheduler),
        ("w_scheduler", LinearScheduler),
        ("guidance_fn", simple_guidance_fn),
        ("step_fn", ode_step_fn),
    ):
        if args[name] != f"{factory.__module__}.{factory.__name__}":
            raise ValueError(f"Unsupported {name} in PixNerd prediction settings")
        args[name] = factory() if name.endswith("scheduler") else factory
    return EulerSampler(**args)


@torch.inference_mode()
def main():
    checkpoint, rows, output_dir, prediction = prepare()
    with TemporaryDirectory() as tmp:
        manifest = Path(tmp) / "samples.json"
        manifest.write_text(json.dumps(rows))
        dataset = ClassSeedDataset(manifest)

    torch.npu.set_device(0)
    torch.npu.conv.allow_hf32 = torch.npu.matmul.allow_hf32 = False
    device = torch.device("npu:0")
    spec = prediction["model"]
    denoise = Denoiser(load_model(checkpoint, spec, device))
    conditioner = LabelConditioner(**spec["conditioner"]["init_args"])
    decoder = PixelAE(**spec["vae"]["init_args"])
    sampler = build_sampler(spec)
    with torch.autocast("npu", dtype=torch.bfloat16):
        for noise, label, item in dataset:
            cond, uncond = conditioner(torch.tensor([label], device=device))
            samples = sampler(denoise, noise[None].to(device), cond, uncond)
            image = decoder.decode(samples)
            if not torch.isfinite(image).all():
                raise ValueError(f"Non-finite pixels in {item['filename']}")
            save_png(
                fp2uint8(image)[0].permute(1, 2, 0).cpu().numpy(), item, output_dir
            )


if __name__ == "__main__":
    main()
