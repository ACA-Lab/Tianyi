# SeedVR2 1.4B

M001214 restores still images at 4× with the six-block FP16 sharp checkpoint and the SeedVR2 VAE. ComfyUI applies one Euler step at CFG 1, with 512-pixel VAE tiles, 128-pixel overlap and color correction disabled. The run uses one A100. [Publisher’s model and ComfyUI plug-in](https://huggingface.co/lvladikov/SeedVR2-1.4B) · [Workflow](workflow.json)

Example input · [input.png](input.png)

```sh
bash tianyi/models/seedvr2_1p4b/run.sh --image /workspace/tianyi/models/seedvr2_1p4b/input.png --output /outputs/upscaled.png --seed 42
python3 evaluation/nasa_iss075_sr/evaluate.py --model seedvr2_1p4b
```

The 10-image ISS075 test measured **24.978586 dB** mean RGB PSNR and **0.659552** mean SSIM. [Evaluation](../../../evaluation/nasa_iss075_sr)
