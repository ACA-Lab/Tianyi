# Clarity v3

Clarity v3 is a Stable Diffusion 1.5 checkpoint for text-to-image generation. The shared loader downloads the published weights and uses the checkpoint's text encoder, UNet and VAE. [Published checkpoint](https://huggingface.co/nDimensional/Clarity/tree/1c005d5ae78d672074765f3ed5a69fa3cc42821d)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/clarity_v3/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/clarity.png
```

The separate GenEval evaluator uses FP16 text encoding and denoising with FP32 VAE decoding, 512 × 512 resolution, 50 PNDM steps, guidance 7.5 and CPU seeds 42–141 on both platforms. With the same scorer, the archived images scored 0.74375 on C500 and 0.775 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model clarity_v3
```
