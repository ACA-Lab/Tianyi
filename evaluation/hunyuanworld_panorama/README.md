# HunyuanWorld-1 panorama evaluation

Generate one panorama with the frozen redwood-forest prompt and seed 42.
The CPU scorer computes cosine similarity between the image and text embeddings
from the same [CLIP ViT-L/14 checkpoint](https://huggingface.co/openai/clip-vit-large-patch14/tree/32bd64288804d66eefd0ccbe215aa642df71cc41).
The score measures text alignment on one image. The aligned run scored **0.28210**
on C500 and **0.28120** on A100.

```sh
python3 -m evaluation.hunyuanworld_panorama.evaluate_MUXIC500 --model hunyuanworld_panorama
```

The command saves the panorama and `clip_score.json` in
`outputs/hunyuanworld_panorama/`.
