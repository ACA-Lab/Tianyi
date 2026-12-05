# CubePart

Decompose a GLB mesh into named parts on two A100s. The shape VAE runs on the first GPU. Qwen3-VL and the denoiser run on the second GPU. The launcher uses the shared CUDA 12.4 image and downloads the pinned weights from Hugging Face and ModelScope. [Model weights](https://huggingface.co/Roblox/cubepart) · [Upstream code](https://github.com/Roblox/cube/tree/3c6d06ddbef3160a1e1950cb13ab63dd12a61e50/cubepart)

```bash
GPU_ID=0,1 tianyi/models/cubepart/run.sh \
  --mesh /workspace/example.glb --parts "Seat" "Steering Wheel" "Frame"
```

[PartObjaverse-Tiny evaluation](../../../evaluation/partobjaverse_cubepart/)
