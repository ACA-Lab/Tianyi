# AnimateDiff-Lightning 8-Step

Load the eight-step motion adapter into Stable Diffusion 1.5 with FP16 weights. The original run kept the pipeline on CUDA, enabled VAE slicing and used Euler with trailing timesteps and a linear beta schedule. Generate 16 frames at 512 × 512 and 8 fps. Sampling uses 8 steps and guidance 1.0 on one A100. [Motion adapter](https://huggingface.co/ByteDance/AnimateDiff-Lightning/tree/027c893eec01df7330f5d4b733bc9485ee02e8b2) · [Base checkpoint](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc)

```sh
bash tianyi/models/animatediff_lightning_8step/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/animatediff_lightning_8step/sample.mp4
```

All 15 videos from `M000287-t2v-16` decoded successfully. The mean across the 16 VBench dimensions was **0.693581**. [Evaluation protocol](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model animatediff_lightning_8step
```
