# Diffusion-As-Shader

The image-to-video launcher downloads the pinned Diffusion-As-Shader and MoGe checkpoints from Hugging Face. The archived single-A100 run used MoGe to render the tracking condition from the input image and generated 49 frames at 720 × 480 and 8 fps, with 50 steps and guidance 6.0 in BF16. Each request uses its own process to match the archived inference route. [Author implementation](https://github.com/IGL-HKUST/DiffusionAsShader)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/diffusion_as_shader/run.sh --image /workspace/tianyi/models/diffusion_as_shader/bear.jpg --prompt "A brown bear catches a fish" --output /outputs/result.mp4
python3 -m evaluation.vbench_i2v.evaluate --model diffusion_as_shader
```

The archived VBench I2V score was **0.7479170588469353** across the 15 frozen image and prompt pairs. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
