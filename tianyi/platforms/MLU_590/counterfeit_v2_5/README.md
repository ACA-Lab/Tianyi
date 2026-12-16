# Counterfeit v2.5 on MLU590

Counterfeit v2.5 is a Stable Diffusion fine-tune for anime illustrations at 512 × 512.
The MLU runs the text encoder, UNet and VAE in FP16. The
[A100 settings](../../../models/counterfeit_v2_5/config.json) specify
20 DDIM steps and guidance 7.5. The CPU uses Philox to approximate
the initial CUDA noise for each seed.

## Inference

Run from the repository root. The first run downloads the
[weights](https://huggingface.co/gsdf/Counterfeit-V2.5/tree/93c5412baf37cbfa23a3278f7b33b0328db581fb) from Hugging Face.

```bash
bash tianyi/platforms/MLU_590/counterfeit_v2_5/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/counterfeit_v2_5/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model counterfeit_v2_5
```

[GenEval](../../../../evaluation/geneval/README.md) generates 100 images with seeds 42–141.
The CPU evaluator averages the single-object and two-object accuracies.
MLU590 scored **0.6375** and A100 scored **0.6125**.
