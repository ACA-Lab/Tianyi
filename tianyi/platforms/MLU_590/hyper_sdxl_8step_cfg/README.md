# Hyper-SD 8-step CFG LoRA on MLU590

Hyper-SD distills SDXL to fewer denoising steps. This variant uses the author's 8-step CFG LoRA at scale 1 with SDXL 1.0. The adapter uses FP16, Euler sampling, guidance 5 and 768 × 768 output, as in the A100 evaluation. The shared image downloads the pinned base and LoRA from Hugging Face. [A100 settings and weights](../../../models/hyper_sdxl_8step_cfg/README.md)

```sh
bash tianyi/platforms/MLU_590/hyper_sdxl_8step_cfg/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hyper_sdxl.png
```

The archived MLU590 run scored **0.58750** over 100 GenEval prompts. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model hyper_sdxl_8step_cfg
```
