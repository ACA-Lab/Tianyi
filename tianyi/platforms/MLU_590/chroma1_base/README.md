# Chroma1 Base on MLU590

[Chroma1 Base](https://huggingface.co/lodestones/Chroma1-Base/tree/50ebe125b67794f4ed8e4985d26a4414ca62aed3) generates images from text. The launcher downloads the pinned Diffusers checkpoint from Hugging Face and loads the T5 text encoder, transformer and VAE in FP16 on one MLU590.

## Inference

The [sampling settings](../../../models/chroma1_base/config.json) use 50 FlowMatch Euler steps with beta sigmas, shift 1 and guidance 7.5. The example writes a 512 × 512 image to `outputs/chroma1_base/bench.png`.

```bash
bash tianyi/platforms/MLU_590/chroma1_base/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/chroma1_base/bench.png
```

## GenEval

The [100-prompt run](../../../../evaluation/geneval/README.md) uses seeds 42–141. On MLU590, 54 of 80 single-object images and 5 of 20 two-object images passed. The mean category accuracy was **0.46250** on MLU590 and **0.48125** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model chroma1_base
```
