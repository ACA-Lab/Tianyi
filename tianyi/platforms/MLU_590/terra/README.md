# Terra v2 on MLU590

[Terra](https://huggingface.co/turing-motors/Terra) continues a road scene from three frames and a trajectory. The example uses the author's left-turn command and writes seven 512 × 288 frames at 10 fps. The tokenizer, world model, frames and trajectory template come from the same pinned Hugging Face revision as the A100 run.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

```bash
tianyi/platforms/MLU_590/terra/run.sh \
  --command curving_to_left/curving_to_left_moderate --seed 42 --output /outputs/terra.mp4
```

Use `--images` with three frame paths and `--trajectories` with a trajectory JSON for your own clip. Sampling uses the A100 Philox thread layout. Rounding can change individual tokens.

## Evaluation

```bash
python3 evaluation/terra_continuation/evaluate_MLU590.py --model terra
```

The [15 cases](../../../../evaluation/terra_continuation/cases.json) use seeds 42–56. The score measures RGB similarity across the three adjacent pairs of generated frames. It does not measure steering accuracy.
