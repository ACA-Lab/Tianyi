# SkyReels-V2 T2V 14B 540P Q4_K_M on MLU590

[SkyReels-V2](https://huggingface.co/wsbagnsv1/SkyReels-V2-T2V-14B-540P-GGUF) generates a 97-frame video from a text prompt. The launcher downloads the Q4_K_M model, UMT5 encoder and Wan VAE from the [pinned Hugging Face revisions](../../../models/skyreels_v2_t2v_540p_q4_k_m/config.json).

## Inference

```bash
bash tianyi/platforms/MLU_590/skyreels_v2_t2v_540p_q4_k_m/run.sh \
    --prompt 'A sailboat turns into the wind at sunrise.' \
    --seed 42 --output /outputs/sailboat.mp4
```

The A100 workflow uses 50 UniPC steps, CFG 6 and shift 8. On MLU590, Flash Attention processes the full sequence. The CPU solves the small UniPC coefficient systems in FP32. The output is a 960 × 544 H.264 video at 24 fps.

## VBench

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model skyreels_v2_t2v_540p_q4_k_m
```

The evaluator generates one video per prompt with seeds 42–56 and reports the mean of 16 VBench dimensions.
