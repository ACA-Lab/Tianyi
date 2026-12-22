# Midjourney v6 LoRA on MLU590

The [Midjourney v6 LoRA](https://huggingface.co/Kvikontent/midjourney-v6) adapts Stable Diffusion 1.5 for text-to-image generation. Both platforms use the [same EMA checkpoint, OpenAI CLIP encoder and LoRA weights](../../../models/midjourney_v6_lora/config.json). Each 512 × 512 image takes 20 PNDM steps at guidance 7.5 in FP16.

## Inference

Run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host to reproduce the initial noise. Run the following commands from the repository root. The first run downloads the weights from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/midjourney_v6_lora/run.sh \
    --prompt 'a lighthouse in a thunderstorm' --seed 42 \
    --output /outputs/midjourney_v6_lora/sample.png
```

## GenEval

The [evaluator](../../../../evaluation/geneval/README.md) generates 100 images on MLU590 with seeds 42–141 and scores them on CPU. The mean of the single-object and two-object accuracy rates was **0.56875** on MLU590 and **0.58750** on A100.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model midjourney_v6_lora
```
