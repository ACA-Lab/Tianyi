# TRELLIS Text Large on MLU590

[TRELLIS Text Large](https://huggingface.co/microsoft/TRELLIS-text-large/tree/4aad9f4a110329a410974d7f41ce5333a9a1fc87) generates a 3D mesh from a prompt. The first run downloads the text checkpoint, shared decoders and CLIP text encoder from Hugging Face.

## Inference

The command saves a mesh to `outputs/lamp.obj`. It uses the same eight steps per stage as the evaluation. Omit `--steps` to use the model default of 25 steps per stage.

```bash
tianyi/platforms/MLU_590/trellis_text_large/run.sh \
    --prompt "lamp" --seed 42 --steps 8 --output /outputs/lamp.obj
```

## Evaluation

The [Google Scanned Objects evaluation](../../../../evaluation/gso_trellis_text/README.md) generates a lamp and a table with seeds 42 and 43. It normalizes each mesh and samples 10,000 points per surface to compare it with a scan from the same category.

```bash
python3 evaluation/gso_trellis_text/evaluate_MLU590.py --model trellis_text_large
```

Mean Chamfer-L1 for these two objects was 0.070055 on MLU590 and 0.071923 on A100. Lower is better.
