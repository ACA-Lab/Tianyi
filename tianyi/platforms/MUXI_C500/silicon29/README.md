# Silicon29

Silicon29 is a Stable Diffusion 1.5 checkpoint for text-to-image generation. The shared loader downloads the published weights and uses the checkpoint's text encoder, UNet and VAE. [Published checkpoint](https://huggingface.co/Xynon/SD-Silicon/tree/248976c6a1b70526b9faebaa197ee04104bc56ef)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/silicon29/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/silicon29.png
```

The separate GenEval evaluator uses FP16 text encoding, denoising and VAE decoding, 512 × 512 resolution, 50 PNDM steps, guidance 7.5 and CPU seeds 42–141 on both platforms. With the same scorer, the archived images scored 0.66875 on C500 and 0.64375 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model silicon29
```
