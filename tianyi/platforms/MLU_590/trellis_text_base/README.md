# TRELLIS Text Base on MLU590

[TRELLIS Text Base](https://huggingface.co/microsoft/TRELLIS-text-base/tree/f8e8cf00c40d53dea26b718e49169ce83cf24c67) generates a 3D mesh from a prompt. The first run downloads the text checkpoint, shared decoders and CLIP text encoder from Hugging Face.

## Inference

The command saves a mesh to `outputs/lamp.obj`. It uses the same eight steps per stage as the evaluation. Omit `--steps` to use the model default of 25 steps per stage.

```bash
tianyi/platforms/MLU_590/trellis_text_base/run.sh \
    --prompt "lamp" --seed 42 --steps 8 --output /outputs/lamp.obj
```

## Evaluation

The [Google Scanned Objects evaluation](../../../../evaluation/gso_trellis_text/README.md) generates a lamp and a table with seeds 42 and 43. It normalizes each mesh and samples 10,000 points per surface to compare it with a scan from the same category.

```bash
python3 evaluation/gso_trellis_text/evaluate_MLU590.py --model trellis_text_base
```

Mean Chamfer-L1 for these two objects was 0.052690 on MLU590 and 0.052685 on A100. Lower is better.
