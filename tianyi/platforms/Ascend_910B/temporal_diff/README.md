# TemporalDiff on Ascend 910B

The runner uses the [TemporalDiff adapter](https://huggingface.co/CiaraRowles/TemporalDiff) with [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [component configs](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5). It generates 16 frames at 512 × 512 and 8 fps in 30 DDIM steps.

```bash
bash tianyi/platforms/Ascend_910B/temporal_diff/run.sh --prompt 'A person swimming in the ocean' --seed 42 --output /outputs/swimmer.mp4
```

The mean over 16 [VBench](../../../../evaluation/vbench_t2v/) dimensions was **0.572268** on 15 prompts.

```bash
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model temporal_diff
```
