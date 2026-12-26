# ContentV-8B on MLU590

[ContentV-8B](https://github.com/bytedance/ContentV) is ByteDance’s text-to-video model.
The first run downloads the [checkpoint](https://huggingface.co/ByteDance/ContentV-8B/tree/40c0e022a2b997448a6a7f89c67df735b540e3e6).
The text encoders and transformer run in BF16 and the Wan VAE decodes in FP32.
Each component moves to the MLU when needed and returns to host memory after use.

## Inference

The [A100 configuration](../../../models/contentv_8b/config.json) uses 50 steps
and guidance 6. The clip contains 49 frames at 768 × 432 and 24 fps.

```bash
bash tianyi/platforms/MLU_590/contentv_8b/run.sh \
    --prompt "A red kite glides above a beach" --seed 42 --output /outputs/kite.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) generates one clip for
each of the 15 fixed prompts and reports the mean across 16 dimensions.

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model contentv_8b
```
