# SeedVR2 1.4B on MetaX C500

SeedVR2 1.4B (M001214) restores still images at 4× with the six-block sharp checkpoint. The C500 uses the same FP16 checkpoint and VAE, BF16 diffusion computation, and one-step Euler workflow as the A100. ComfyUI makes one tensor contiguous before the AdaSingle addition on C500. [Publisher’s weights and ComfyUI plug-in](https://huggingface.co/lvladikov/SeedVR2-1.4B/tree/a47293eab2562560ac4eaba531bd570bdaf29bca)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500).

Example input · [input.png](../../../models/seedvr2_1p4b/input.png)

```sh
bash tianyi/platforms/MUXI_C500/seedvr2_1p4b/run.sh \
  --image /workspace/tianyi/models/seedvr2_1p4b/input.png \
  --output /outputs/upscaled.png --seed 42
```

## Evaluation

```sh
python3 evaluation/nasa_iss075_sr/evaluate_MUXIC500.py --model seedvr2_1p4b
```

The ten NASA ISS075 test images measured **24.984843 dB** mean RGB PSNR and **0.659760** mean SSIM on C500. [Evaluation](../../../../evaluation/nasa_iss075_sr)
