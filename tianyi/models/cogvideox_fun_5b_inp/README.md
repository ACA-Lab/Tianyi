# CogVideoX-Fun 5B InP

Generate a 49-frame, 672 × 384 video at 8 fps from one image and a prompt. The archived A100 run used EulerDiscreteScheduler, 50 steps, guidance scale 6 and model CPU offload. The native image helper keeps the first frame and masks the other 48. [Model release](https://huggingface.co/alibaba-pai/CogVideoX-Fun-5b-InP/tree/d1447696bee31ee95178ad600d5778b1d24029de) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515) · [Sampling settings](config.json)

The software profile uses Diffusers 0.39.0, Transformers 4.57.1 and FlashAttention 2.7.4.post1. The VAE encodes and decodes in FP32, including a cast at the decode boundary. T5 and the transformer use BF16.

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/cogvideox_fun_5b_inp/run.sh --image /workspace/tianyi/models/cogvideox_fun_5b_inp/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/cogvideox_fun_5b_inp/sample.mp4
```

Run the full 15-video evaluation from the repository root. All 15 archived videos decoded successfully. The mean across the ten VBench I2V dimensions was **0.8151988627749521**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model cogvideox_fun_5b_inp
```
