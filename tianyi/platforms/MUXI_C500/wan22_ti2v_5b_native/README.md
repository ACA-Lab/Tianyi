# Wan2.2 TI2V-5B on MetaX C500

Wan2.2 TI2V-5B generates video from text or an initial image. This example uses text alone. The native Wan pipeline loads the [original weights](https://huggingface.co/Wan-AI/Wan2.2-TI2V-5B), runs UMT5 on CPU and uses a BF16 transformer with MACA FlashAttention on one C500.

```sh
bash tianyi/platforms/MUXI_C500/wan22_ti2v_5b_native/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/wan22_ti2v_5b_native/swimmer.mp4
```

The [shared settings](../../../models/wan22_ti2v_5b_native/config.json) use 50 UniPC steps, shift 5 and guidance 5. Each clip has 121 frames at 1280 × 704 and 24 fps. The [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) averaged **0.717169** on C500 and **0.694643** on A100 across 16 dimensions.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan22_ti2v_5b_native
```
