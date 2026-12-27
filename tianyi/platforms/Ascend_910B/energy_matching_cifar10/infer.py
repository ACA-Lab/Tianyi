from unittest.mock import patch

import torch
import torchsde
from torchsde._brownian import brownian_interval

from tianyi.models.energy_matching_cifar10.infer import BrownianBatch, load_model, main
from tianyi.platforms.Ascend_910B.ddpm_noise import Philox
from tianyi.platforms.Ascend_910B.device import use_fp32


def gaussian(size, dtype, device, seed):
    return Philox(int(seed), 1).draw(size, device=device, dtype=dtype)


class HostBrownianBatch(BrownianBatch):
    def __call__(self, start, end):
        return super().__call__(start, end).to("npu:0")


class Drift(torch.nn.Module):
    """Capture the negative energy gradient once per batch size."""

    def __init__(self, model):
        super().__init__()
        self.model = model
        self.graphs = {}

    def gradient(self, time, values):
        with torch.enable_grad():
            images = values.detach().requires_grad_(True)
            potential = self.model.potential(images, time)
            return -torch.autograd.grad(potential, images, torch.ones_like(potential))[
                0
            ]

    def capture(self, time, values):
        time = time.clone()
        values = values.clone()
        reference = self.model(time, values).detach()
        for _ in range(3):
            self.gradient(time, values)
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            output = self.gradient(time, values)
        graph.replay()
        torch.testing.assert_close(reference.cpu(), output.cpu(), rtol=2e-4, atol=1e-5)
        return graph, time, values, output

    def forward(self, time, values):
        batch = len(values)
        if batch not in self.graphs:
            self.graphs[batch] = self.capture(time, values)
        graph, captured_time, captured_values, output = self.graphs[batch]
        captured_time.copy_(time)
        captured_values.copy_(values)
        graph.replay()
        return output.clone()


def load_drift(config):
    return Drift(load_model(config, device="npu:0", map_location="cpu"))


@torch.no_grad()
def generate(sde, seeds, t_end, step_size):
    initial = torch.cat(
        [gaussian((1, 3, 32, 32), torch.float32, "cpu", seed) for seed in seeds]
    )
    values = initial.flatten(1)
    times = torch.arange(0.0, t_end + 1e-9, step_size, dtype=initial.dtype)
    brownian = HostBrownianBatch(seeds, values, t_end)
    solution = torchsde.sdeint(
        sde, values.to("npu:0"), times, method="heun", dt=step_size, bm=brownian
    )
    images = solution[-1].reshape_as(initial).clamp(-1, 1)
    return ((images + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()


if __name__ == "__main__":
    use_fp32()
    torch.backends.mha.set_fastpath_enabled(False)
    with patch.object(brownian_interval, "_randn", gaussian):
        main(loader=load_drift, sampler=generate)
