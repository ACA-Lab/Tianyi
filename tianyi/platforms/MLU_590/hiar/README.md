# HiAR on MLU590

[HiAR](https://github.com/Jacky-hate/HiAR) generates video from text. At each denoising step, it processes the video in blocks of three latent frames. Each block uses earlier blocks at the same noise level.

## Inference

The [shared configuration](../../../models/hiar/config.json) pins the [HiAR EMA checkpoint](https://huggingface.co/jackyhate/HiAR) and [Wan 2.1 components](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B). The first run downloads both from Hugging Face.

HiAR uses the shared A100 sine and cosine tables for the initial noise and each block update. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4 and copy `sin.raw` and `cos.raw` to `$HF_HOME/tianyi/a100-sincos/` on the MLU host.

```bash
bash tianyi/platforms/MLU_590/hiar/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/hiar.mp4
```

One MLU590 runs the four-step sampler in BF16. The text encoder loads its weights on demand. The decoder turns 21 latent frames into an 81-frame video at 832 × 480 and 16 fps.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model hiar
```

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) generates 15 clips on MLU590 with seeds 42–56. It scores the clips on CPU and reports the mean across 16 dimensions.
