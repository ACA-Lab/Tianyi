# AnimateDiff-Lightning 8-Step on Ascend 910B

The runner downloads the [motion adapter](https://huggingface.co/ByteDance/AnimateDiff-Lightning) and [Stable Diffusion 1.5](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5). Eight Euler steps produce 16 frames at 512 × 512 and 8 fps.

```bash
bash tianyi/platforms/Ascend_910B/animatediff_lightning_8step/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.681511** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model animatediff_lightning_8step
```
