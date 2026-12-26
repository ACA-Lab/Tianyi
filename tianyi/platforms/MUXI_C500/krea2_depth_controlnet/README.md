# Krea 2 Depth ControlNet on MetaX C500

Krea 2 Turbo edits an image while preserving its depth structure.
[Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Large-hf)
estimates depth from the source. The [depth adapter](https://huggingface.co/Patil/Krea-2-depth-controlnet)
guides [Krea 2 Turbo](https://huggingface.co/krea/Krea-2-Turbo/tree/98e0fe118d17c9e3547fbb2e25acdbae2cadf7c7) for eight
steps with CFG 0 and mu 1.15. The C500 launcher runs the
[A100 pipeline](../../../models/krea2_depth_controlnet/infer.py) in eager mode.

## Inference

Follow the [C500 setup](../README.md#setup). Accept the Krea 2 Turbo terms on Hugging Face and set
`HF_TOKEN` to a read token for that account. The launcher downloads the
[upstream code](https://github.com/Tanmaypatil123/Krea-2-controlnet)
and weights on first use.

Example input · [source.jpg](../../../models/krea2_depth_controlnet/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/krea2_depth_controlnet/run.sh \
  --image /workspace/tianyi/models/krea2_depth_controlnet/source.jpg \
  --prompt 'Render the scene as a hand-painted miniature.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

The [ImgEdit evaluation](../../../../evaluation/imgedit/README.md) runs
50 single-turn edits with seeds 42 through 91. ImgEdit Judge scores
three dimensions per edit and reports a normalized mean.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model krea2_depth_controlnet
```
