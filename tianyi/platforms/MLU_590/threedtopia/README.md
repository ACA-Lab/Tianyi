# 3DTopia Stage 1 on MLU590

[3DTopia](https://github.com/3DTopia/3DTopia) turns a prompt into a textured
3D mesh. Stage 1 samples a triplane with DDIM for 200 steps at guidance 7.5,
then renders 48 views at 128 × 128. The network runs in FP32 on MLU590.
Mesh coloring keeps the ray coordinates in FP64 on the CPU until grid sampling.

## Inference

Run from the repository root with the shared MLU590 image. The first run
downloads [3DTopia](https://huggingface.co/3DTopia/3DTopia) and OpenAI CLIP
ViT-L/14.

```sh
bash tianyi/platforms/MLU_590/threedtopia/run.sh --prompt 'A rusty boat' --output /outputs/boat
```

The mesh and preview are saved as `outputs/boat/sample_0_0.ply` and
`outputs/boat/sample_0_0.mp4`.

## Evaluation

```sh
python3 evaluation/gpteval3d/evaluate_MLU590.py --model threedtopia
```

The evaluator fetches the GPT-Eval3D tournament prompts and runs the fixed
25 examples with seed 0. It scores each decoded video frame against the prompt
with CLIP ViT-L/14 and writes the mean to `outputs/threedtopia/gpteval3d/metrics.json`.
