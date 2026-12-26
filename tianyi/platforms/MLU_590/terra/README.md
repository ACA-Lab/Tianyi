# Terra v2 on MLU590

[Terra](https://huggingface.co/turing-motors/Terra) continues a road scene from three frames and a trajectory. The example uses the author's left-turn command and writes seven 512 × 288 frames at 10 fps. The tokenizer, world model, frames and trajectory template come from the same pinned Hugging Face revision as the A100 run.

## Inference

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example inputs · [road-00.jpg](../../../models/terra/road-00.jpg) · [road-01.jpg](../../../models/terra/road-01.jpg) · [road-02.jpg](../../../models/terra/road-02.jpg)

```bash
tianyi/platforms/MLU_590/terra/run.sh \
  --images /workspace/tianyi/models/terra/road-00.jpg \
           /workspace/tianyi/models/terra/road-01.jpg \
           /workspace/tianyi/models/terra/road-02.jpg \
  --command curving_to_left/curving_to_left_moderate --seed 42 \
  --output /outputs/terra.mp4
```

Omit `--images` to use the author’s three frames with the same trajectory.

Use `--images` with three frame paths and `--trajectories` with a trajectory JSON for your own clip. Sampling uses the A100 Philox thread layout. Rounding can change individual tokens.

## Evaluation

```bash
python3 evaluation/terra_continuation/evaluate_MLU590.py --model terra
```

The [15 cases](../../../../evaluation/terra_continuation/cases.json) use seeds 42–56. The score measures RGB similarity across the three adjacent pairs of generated frames. It does not measure steering accuracy.
