# Unico Castagna 2.0

The runner downloads [Unico Castagna 2.0](https://huggingface.co/Cinnamomo/unico/tree/ad38205c42728b92db3ff3771b9bf104aae87034/legacy) and loads the checkpoint's own CLIP, UNet and VAE. On one A100 it uses FP16, 512 × 512 images, 50 PNDM steps, guidance 7.5 and CPU-seeded noise.

```bash
bash tianyi/models/unico_castagna_2/run.sh \
    --prompt "A bicycle beside a stone wall" --seed 42 --output outputs/unico_castagna_2/bicycle.png
```

The archived [GenEval100](../../../evaluation/geneval/README.md) score was **0.74375**.

```bash
python3 evaluation/geneval/evaluate.py --model unico_castagna_2
```
