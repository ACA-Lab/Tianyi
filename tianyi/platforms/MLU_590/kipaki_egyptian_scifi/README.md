# Kipaki Egyptian Sci-Fi on MLU590

[Kipaki Egyptian Sci-Fi](https://huggingface.co/Conflictx/Kipaki-EgyptianSciFi/tree/c33c93ff0405ad4b502a1abf89e4033f09420a95) is a textual inversion embedding for Stable Diffusion 2.1. Include `Kipaki` in the prompt to activate the learned style.

## Inference

Run from the repository root with the shared MLU590 image and [A100 noise tables](../chronoedit_14b/README.md#inference). The first run downloads [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1) from ModelScope and `Kipaki-150.pt` from Hugging Face. The [A100 configuration](../../../models/kipaki_egyptian_scifi/config.json) sets four DDIM steps and guidance 7.5 at 512 × 512 in FP16.

```sh
bash tianyi/platforms/MLU_590/kipaki_egyptian_scifi/run.sh \
    --prompt 'a spacecraft above ancient Egyptian temples, Kipaki, detailed illustration' --seed 42 --output /outputs/kipaki_egyptian_scifi/temples.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kipaki_egyptian_scifi
```

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unchanged prompts with seeds 42–141. None contains `Kipaki`, so the score measures object generation without activating the style. The CPU detector scored **0.10625** on both platforms (17/80 single-object and 0/20 two-object prompts).
