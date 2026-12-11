# ChenkinNoob XL v0.2 on MLU590

ChenkinNoob XL v0.2 is an SDXL text-to-image checkpoint. The shared MLU590 image downloads the pinned single-file weights and SDXL configuration from Hugging Face. Both platforms use FP16, 28 Euler steps, guidance 5.5 and the same fixed negative prompt for 1024 × 1024 images. [Checkpoint and settings](../../../models/chenkinnoob_xl_v0_2/config.json)

```sh
bash tianyi/platforms/MLU_590/chenkinnoob_xl_v0_2/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/chenkinnoob_xl_v0_2/bench.png
```

On the 100-prompt GenEval subset, MLU590 scored **0.51875** and A100 scored **0.51250**. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model chenkinnoob_xl_v0_2
```
