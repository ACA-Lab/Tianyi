# Forza-ia

[Forza-ia](https://huggingface.co/Finisha-LLM/Forza-ia) generates 64 × 64 drawings from 128-dimensional Gaussian latents.

```bash
scripts/run_a100.sh a100-cu124-py310 python -m tianyi.models.forza_ia.infer \
  --seed 42 --output runs/forza-ia/drawing.png
```

See the [distribution evaluation](../../../evaluation/child_drawing_hog/).
