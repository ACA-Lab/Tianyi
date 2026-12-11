"""Decompose a mesh into named parts on one MetaX C500."""

import os

import torch
from cube_part.pipelines import PartShapeDenoiserPipeline

from tianyi.models.cubepart.infer import main


class StagedPipeline(PartShapeDenoiserPipeline):
    denoising_device = torch.device("cuda:0")

    def place_models(self):
        self.device = self.denoising_device
        self.system.shape_model.to(self.device)

    def input_to_part_shape(self, *args, **kwargs):
        self.system.shape_model.to("cpu")
        torch.cuda.empty_cache()
        self.system.base_model.to(self.device)
        self.system.diffusion_model.to(self.device)
        self.system.shape_model_shift.data = self.system.shape_model_shift.data.to(
            self.device
        )
        self.system.shape_model_scale.data = self.system.shape_model_scale.data.to(
            self.device
        )
        return super().input_to_part_shape(*args, **kwargs)

    def prepare_latents(self, batch_size, num_latents, seed=None):
        if path := os.environ.get("CUBEPART_INITIAL_NOISE"):
            noise = torch.load(path, map_location="cpu", weights_only=True)
            shape = (batch_size, num_latents, self.system.shape_model.cfg.embed_dim)
            if noise.shape != shape or noise.dtype != torch.float32:
                raise ValueError(f"Expected FP32 initial noise with shape {shape}")
            return noise.to(self.device)
        return super().prepare_latents(batch_size, num_latents, seed)

    def decode_shape(self, shape_ids, *args, **kwargs):
        self.system.base_model.to("cpu")
        self.system.diffusion_model.to("cpu")
        torch.cuda.empty_cache()
        self.system.shape_model.to(self.device)
        kwargs["chunk_size"] = 2048
        return super().decode_shape(shape_ids, *args, **kwargs)


if __name__ == "__main__":
    main(StagedPipeline)
