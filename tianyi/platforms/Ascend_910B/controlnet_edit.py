"""Run SD 1.5 ControlNet edits with the benchmark's PyTorch 2.6 CPU generator."""

from functools import partial
from pathlib import Path

from tianyi.models.image_to_image import run_cli
from tianyi.platforms.Ascend_910B.cpu_noise import cpu_noise, start_generator
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.sd15_edit import sampling_noise


def run_edit(pipe, request, sampling, *, worker, edit):
    seed = request["seed"]

    def draw(shape, *, generator, device, dtype):
        nonlocal seed
        tensor = cpu_noise(worker, seed, shape, dtype)
        seed = None
        return tensor.to(device)

    with sampling_noise(pipe, draw):
        edit(pipe, request, sampling)


def move_to_npu(pipe):
    pipe.to("npu:0")


def main(name, loader, edit):
    use_fp32()
    config = Path(__file__).resolve().parents[2] / "models" / name / "config.json"
    with start_generator() as worker:
        run_cli(loader, partial(run_edit, worker=worker, edit=edit), config, __doc__)
