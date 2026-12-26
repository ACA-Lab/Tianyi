# Morphic Wan2.2 Frames-to-Video on MetaX C500

Morphic generates a video between two endpoint images. The C500 launcher
runs the same Wan2.2 I2V-A14B model and high-noise LoRA as A100, with BF16,
four FSDP ranks, Ulysses sequence parallelism and no model offload. It
generates 81 frames with 40 UniPC steps and an 832 × 480 area budget.
[Model](https://huggingface.co/morphic/Wan2.2-frames-to-video) · [Author implementation](https://github.com/morphicfilms/frames-to-video)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICES` to the four
allocated render nodes in one XLink group. The launcher downloads the pinned base and adapter on first use.
[C500 setup](../README.md#setup)

Example inputs · [avatar.png](../../../models/morphic_frames_to_video/avatar.png) · [avatar-end.png](../../../models/morphic_frames_to_video/avatar-end.png)

```sh
bash tianyi/platforms/MUXI_C500/morphic_frames_to_video/run.sh \
  --start /workspace/tianyi/models/morphic_frames_to_video/avatar.png \
  --end /workspace/tianyi/models/morphic_frames_to_video/avatar-end.png \
  --output /outputs/transition.mp4
```

## Evaluation

The evaluator downloads 15 fixed Kubric clips with seeds 42 through 56.
It scores the 16 unconditioned frames in each clip after aligning the
18 reference positions to the 81 generated frames.
[Evaluation protocol](../../../../evaluation/kubric_interpolation/README.md)

```sh
python3 -m evaluation.kubric_interpolation.evaluate_MUXIC500
```
