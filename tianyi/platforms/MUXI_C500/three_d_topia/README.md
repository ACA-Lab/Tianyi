# 3DTopia Stage 1 on MetaX C500

[3DTopia](https://github.com/3DTopia/3DTopia) turns a text prompt into a textured mesh and a turntable video. The C500 runs text encoding and FP32 diffusion with DDIM, 200 steps and guidance 7.5. The CPU decodes the triplanes, extracts the mesh on a 128³ grid and renders 48 views at 128 × 128.

## Inference

[Build the shared image and select a C500](../whitebox_cartoonizer/README.md). The first run downloads the [Stage 1 weights](https://huggingface.co/3DTopia/3DTopia/tree/42290b4e69239a7091a6814115a3094c0b806d96) and OpenAI CLIP ViT-L/14.

```sh
bash tianyi/platforms/MUXI_C500/three_d_topia/run.sh \
  --prompt "A torn hat" --seed 0 --output /outputs/hat
```

The command writes `mesh.ply` and `turntable.mp4` under `outputs/hat/`.

## Evaluation

```sh
python3 -m evaluation.gpteval3d_3dtopia.evaluate_MUXIC500 --model three_d_topia
```

The [GPT-Eval3D evaluation](../../../../evaluation/gpteval3d_3dtopia/README.md) scores all 48 views for each of 25 prompts with CLIP ViT-L/14.
