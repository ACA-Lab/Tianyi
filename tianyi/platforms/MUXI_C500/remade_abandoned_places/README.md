# Remade Abandoned Places on MetaX C500

[Abandoned Places](https://huggingface.co/Remade-AI/Abandoned-Places) is a
video LoRA for scenes of deserted buildings and landscapes. The runner
uses [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) and the
[A100 loader](../../../models/remade_wan_t2v.py). It merges the 400 matching
LoRA pairs on the CPU and runs the BF16 transformer on one C500.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned card. The first run downloads
the base model and adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/remade_abandoned_places/run.sh \
  --prompt 'an abandoned mansion in a grove of trees' --seed 42 --output /outputs/mansion.mp4
```

Each clip has 33 frames at 480 × 320 and 8 fps. DPM++ runs for 30 steps
with guidance 6 and shift 5.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts
and seeds 42–56. The CPU scorer averages the 16 dimension scores.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_abandoned_places
```
