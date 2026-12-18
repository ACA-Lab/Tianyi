# RPG v4 on MLU590

[RPG v4](https://huggingface.co/Anashel/rpg) is a Stable Diffusion 1.5 checkpoint for fantasy characters and scenes. The [A100 configuration](../../../models/rpg_v4/config.json) uses DDIM with 20 steps, guidance 7.5 and no negative prompt.

## Inference

Prepare the [shared A100 noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the checkpoint, SD 1.5 configuration and CLIP files from Hugging Face. The pipeline runs in FP16 and produces a 512 × 512 image.

```sh
bash tianyi/platforms/MLU_590/rpg_v4/run.sh \
    --prompt 'a ranger in a forest' --seed 42 --output /outputs/ranger.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts unchanged with seeds 42–141. The CPU scorer reported **0.71875** on both platforms.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model rpg_v4
```
