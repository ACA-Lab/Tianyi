# MIX-Pro V4 on MLU590

[MIX-Pro V4](https://huggingface.co/AIARTCHAN/MIX-Pro-V4) is an anime
illustration checkpoint. The first pass uses DPM++ 2M Karras for 20 steps
at 512 × 768 with CFG 7 and CLIP skip 2. UltraSharp enlarges the image
before an eight-step refinement at 1024 × 1536 with denoising strength 0.5.

## Inference

The first run downloads the [checkpoint](https://huggingface.co/GIMG/AIChan_Model/tree/2a1edc1980f150f35a71abbc37e9d9f43b5b5e7e/Blend/MIX-Pro/V4)
and [UltraSharp](https://huggingface.co/Kim2091/UltraSharp) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/mix_pro_v4/run.sh --prompt 'a seaside town at sunset' \
    --seed 42 --output /outputs/mix_pro_v4.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval) uses the first 100 prompts and seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model mix_pro_v4
```

The detector runs on MLU590. Use `--score-only outputs/mix_pro_v4/geneval100` to score the A100 images with the same detector.
