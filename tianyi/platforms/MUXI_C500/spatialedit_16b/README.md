# SpatialEdit-16B on MetaX C500

[SpatialEdit](https://github.com/EasonXiao-888/SpatialEdit) edits the position,
orientation and appearance of objects from text instructions. A single C500
runs Qwen and the denoiser in sequence, keeping the other model in host memory.
The [A100 pipeline](../../../models/spatialedit_16b/README.md) and C500 use
BF16, the merged camera-edit LoRA, 1024-base aspect ratio buckets, 30 steps
and guidance 5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your card's render node. The runner downloads the [model and LoRA](https://huggingface.co/EasonXiao-888/SpatialEdit-16B),
[Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct)
and [Wan VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B) on first use.

Example input · [mug.png](../../../models/spatialedit_16b/mug.png)

```sh
bash tianyi/platforms/MUXI_C500/spatialedit_16b/run.sh \
  --image /workspace/tianyi/models/spatialedit_16b/mug.png \
  --prompt 'Rotate the object to show its front left side.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

Prepare and generate the [50 ImgEdit pairs](../../../../evaluation/imgedit/README.md)
on C500. Share the full output directory with the A100 host for scoring.
The same A100 Judge scored the C500 edits at 0.746 and the A100 edits at 0.738.

```sh
# C500
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model spatialedit_16b --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model spatialedit_16b --phase generate

# A100
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model spatialedit_16b --phase score
```
