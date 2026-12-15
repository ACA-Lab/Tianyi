# Remade Eye Close Up on MetaX C500

[Eye Close Up](https://huggingface.co/Remade-AI/Eye-Close-Up) is a Wan2.1
video adapter. This text-to-video workflow uses [Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B)
and applies the same 400 LoRA pairs as the [A100 loader](../../../models/remade_wan_t2v.py).
The other 80 pairs belong to image conditioning layers absent from the T2V model.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
the weights from Hugging Face. T5 runs on the CPU. One C500 runs the
transformer in BF16 after the FP32 adapter merge.

```sh
bash tianyi/platforms/MUXI_C500/remade_eye_close_up/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/eye.mp4
```

Each clip has 33 frames at 480 × 320 and 8 fps. The sampler uses 30 DPM++
steps, guidance 6 and shift 5.

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 unchanged
prompts and seeds 42–56. The CPU scorer averages 16 dimensions with equal
weight. The mean was **0.685691** on C500 and **0.687646** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model remade_eye_close_up
```
