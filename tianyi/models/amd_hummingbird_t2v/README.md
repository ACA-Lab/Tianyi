# AMD Hummingbird T2V

Generate 512 × 320 video with the [author's 0.9B T2V-Turbo pipeline](https://github.com/AMD-AGI/Hummingbird/tree/cef62066c1d4ddc7475518d5d10a5abb48ddefc2). The runner downloads the merged no-FlashAttention checkpoint from [Hugging Face](https://huggingface.co/amd/AMD-Hummingbird-T2V). It uses one A100 in FP16 and generates 26 frames at 8 fps with eight denoising steps.

```bash
bash tianyi/models/amd_hummingbird_t2v/run.sh \
    --prompt "A sailboat crosses a lake at sunrise" --seed 42 \
    --output outputs/sailboat.mp4
```

The archived run decoded all 15 videos and scored **0.7064758589333233** across the 16 [VBench dimensions](../../../evaluation/vbench_t2v/).

```bash
python3 evaluation/vbench_t2v/evaluate.py --model amd_hummingbird_t2v
```
