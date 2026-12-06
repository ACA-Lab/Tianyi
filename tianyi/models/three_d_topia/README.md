# 3DTopia Stage1

[3DTopia](https://github.com/3DTopia/3DTopia) generates a mesh and turntable video from text. The A100 configuration uses DDIM with 200 steps, guidance 7.5, and 128-pixel renders.

```bash
bash tianyi/models/three_d_topia/run.sh --prompt 'A torn hat' --seed 0 --output /outputs/hat
```

The GPT-Eval3D evaluation runs 25 prompts and scores all 48 native views per prompt with OpenAI CLIP ViT-L/14. The mean cosine score multiplied by 100 was 20.363122 on one A100 (M000011-obj3d-20).

```bash
python3 -m evaluation.gpteval3d_3dtopia.evaluate
```
