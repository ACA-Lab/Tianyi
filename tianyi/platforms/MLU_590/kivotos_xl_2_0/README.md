# Kivotos XL 2.0 on MLU590

Kivotos XL 2.0 is a text-to-image model based on SDXL. The shared MLU590 image downloads the same pinned Diffusers components used by the A100 entry from the Hugging Face mirror. Both use FP16, a CPU generator and 50 Euler Ancestral steps with guidance 7.5 for 512 × 512 images. [Checkpoint and settings](../../../models/kivotos_xl_2_0/config.json)

```sh
bash tianyi/platforms/MLU_590/kivotos_xl_2_0/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/kivotos_xl_2_0/bench.png
```

Both platforms scored **0.675** on the 100-prompt GenEval subset. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model kivotos_xl_2_0
```
