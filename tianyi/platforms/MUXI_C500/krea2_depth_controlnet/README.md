# Krea 2 Depth ControlNet on MetaX C500

Krea 2 Turbo edits an image while preserving its depth structure.
[Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf)
estimates depth from the source. The [depth adapter](https://huggingface.co/Patil/Krea-2-depth-controlnet)
guides [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo) for eight
steps with CFG 0 and mu 1.15. The C500 launcher runs the
[A100 pipeline](../../../models/krea2_depth_controlnet/infer.py) in eager mode.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned
render node. Put the source photo in `outputs/source.jpg`. The launcher
downloads the [upstream code](https://github.com/Tanmaypatil123/Krea-2-controlnet)
and weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/krea2_depth_controlnet/run.sh \
  --image /outputs/source.jpg --prompt "Render the scene as a hand-painted miniature." \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) runs
50 single-turn edits with seeds 42 through 91. ImgEdit Judge scores
three dimensions per edit and reports a normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_depth_controlnet
```
