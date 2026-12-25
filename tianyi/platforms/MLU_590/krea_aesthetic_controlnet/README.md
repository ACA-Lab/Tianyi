# KREA Aesthetic ControlNet on MLU590

[KREA Aesthetic ControlNet](https://huggingface.co/krea/aesthetic-controlnet/tree/ed3b66ba613da7d04ac0f86eb1f313564ba68d70) guides text-to-image generation with edges from the author's `krea.jpg`. The [A100 loader](../../../models/krea_aesthetic_controlnet/infer.py) applies Canny thresholds of 100 and 200 at the original 1024 × 1024 resolution. ControlNet resizes the edge map to 768 × 768.

## Inference

The launcher downloads the model and reference image from Hugging Face. Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) for the initial noise and the 20 Euler draws. Both platforms use FP16, 20 Euler ancestral steps, guidance 4 and ControlNet scale 1.

```sh
bash tianyi/platforms/MLU_590/krea_aesthetic_controlnet/run.sh \
    --prompt 'a photo of a bench' --seed 42 \
    --output /outputs/krea_aesthetic_controlnet/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) keeps the Canny image fixed across all 553 prompts with seeds 42–594. Scoring runs on CPU.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model krea_aesthetic_controlnet --full
```
