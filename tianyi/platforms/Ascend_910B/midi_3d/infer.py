"""Generate a GLB scene from an image and an instance mask with MIDI-3D."""

from unittest.mock import patch

from midi.pipelines import pipeline_midi

from tianyi.models.midi_3d import infer
from tianyi.platforms.Ascend_910B.device import use_fp32
from tianyi.platforms.Ascend_910B.noise import sfu_noise


def reconstruct(config, image, mask, output, seed):
    use_fp32()
    with patch.object(pipeline_midi, "randn_tensor", sfu_noise):
        infer.reconstruct(config, image, mask, output, seed, device="npu:0")


if __name__ == "__main__":
    infer.main(reconstruct)
