# ContentV-8B

The [ContentV-8B checkpoint](https://huggingface.co/ByteDance/ContentV-8B/tree/40c0e022a2b997448a6a7f89c67df735b540e3e6) downloads automatically. The runner uses one A100 with model CPU offload, BF16 denoising and an FP32 Wan VAE. It generates 49 frames at 768 × 432 and 24 fps using 50 steps and the author's default guidance of 6.

```bash
bash tianyi/models/contentv_8b/run.sh \
    --prompt "A red kite glides above a beach" --seed 42 --output outputs/contentv_8b/kite.mp4
```

The runner uses ContentV’s original Diffusers video exporter at 24 fps.
The [VBench T2V](../../../evaluation/vbench_t2v/README.md) run scored **0.733975** across 16 dimensions on 15 prompts.

```bash
python3 evaluation/vbench_t2v/evaluate.py --model contentv_8b
```
