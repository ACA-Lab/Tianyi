# GPT-Eval3D for 3DTopia Stage 1

The evaluation downloads the [GPT-Eval3D tournament-v0 prompts](https://github.com/3DTopia/GPTEval3D/blob/0bd0630464be1779008d85310b810d677a4d598f/data/tournament-v0/prompts.json) and uses the [same 25 indices](../gpteval3d/prompt_indices.txt) as the A100 run. Each prompt uses seed 0.

## MetaX C500

Follow the [3DTopia setup](../../tianyi/platforms/MUXI_C500/three_d_topia/README.md), then run from the repository root.

```sh
python3 -m evaluation.gpteval3d_3dtopia.evaluate_MUXIC500 --model three_d_topia
```

OpenAI CLIP ViT-L/14 scores each native 128 × 128 frame against its prompt. The evaluator averages cosine similarity multiplied by 100 over the 48 frames of each video and then over the 25 prompts. Per-view scores and the overall mean are in `outputs/three_d_topia/gpteval3d/metrics.json`.

On these 25 prompts the A100 mean was 20.363122. Scoring the archived C500 videos frame by frame with the same FP16 CLIP model gave 20.417806, a relative difference of 0.27%.
