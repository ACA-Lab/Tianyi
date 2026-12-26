# ColoringBookRedmond V2 on MLU590

ColoringBookRedmond V2 is an SDXL LoRA for coloring-book illustrations. The shared MLU590 image downloads the pinned adapter from Hugging Face and SDXL base components from ModelScope. Both platforms use FP16, 20 Euler steps and guidance 5 at 512 × 512. [Checkpoint and settings](../../../models/coloringbook_redmond_v2/config.json)

```sh
bash tianyi/platforms/MLU_590/coloringbook_redmond_v2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/coloringbook_redmond_v2/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.38750** and A100 scored **0.40625**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model coloringbook_redmond_v2
```
