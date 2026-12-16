# AnimateDiff SDXL Motion Adapter Beta

Generate 16 frames at 768 × 768 and 4 fps. The A100 run used the FP16 motion adapter on SDXL 1.0 with 30 Euler steps, guidance 7 and a CUDA generator. The VAE switches to FP32 for decoding. [Motion adapter](https://huggingface.co/Warvito/animatediff-motion-adapter-sdxl-v1-0-beta/tree/a5dd2689927c146ecfd51eb1b44ed307b07a4a95) · [Base and inference settings](config.json)

```sh
bash tianyi/models/animatediff_motion_sdxl_beta/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_motion_sdxl_beta/sample.mp4
```

With the motion UNet initialization seed fixed and lossless RGB video export, the 15-prompt evaluation scored **0.619908** across the 16 VBench dimensions. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_motion_sdxl_beta
```
