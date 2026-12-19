# Wan2.2 TI2V-5B Native on MLU590

[Wan2.2 TI2V-5B](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B) supports text and image conditioning. This entry uses the [publisher's text-to-video pipeline](https://github.com/Wan-Video/Wan2.2/tree/1ea34ff48f87168174e12956e200b1d908b1c5ff). One MLU590 runs the BF16 transformer and the VAE. The text encoder runs on CPU.

## Inference

The first run downloads the model from Hugging Face. To reproduce the A100 noise sequence, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with the same `HF_HOME`. The MLU uses the cached sine and cosine tables for every seed.

```bash
bash tianyi/platforms/MLU_590/wan22_ti2v_5b_native/run.sh \
    --prompt "A small boat crossing a lake at dawn" --seed 42 \
    --output /outputs/boat.mp4
```

The [shared settings](../../../models/wan22_ti2v_5b_native/config.json) produce 121 frames at 1280 × 704 and 24 fps with 50 UniPC steps, guidance 5 and shift 5.

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan22_ti2v_5b_native
```

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts and seeds 42–56. The CPU scorer averages the 16 dimension scores.
