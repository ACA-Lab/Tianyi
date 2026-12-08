# Kenshi 01 ClipFix

Kenshi 01 ClipFix is a Stable Diffusion 1.5 text-to-image checkpoint. The shared loader downloads the ClipFix release and runs the text encoder and UNet in FP16 with the bundled VAE in FP32. [Published checkpoint](https://huggingface.co/SweetLuna/Kenshi/tree/df91362aaa3307adb89e4dec81e1f05cad5646eb)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/kenshi_01_clipfix/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/kenshi.png
```

The separate GenEval evaluator uses the same 100 prompts, 512 × 512 images, 50 PNDM steps, guidance 7.5 and CPU seeds 42–141 on both platforms. The three components loaded from ClipFix match the components reconstructed for C500 acceptance. With the same scorer, the archived images scored 0.73125 on C500 and 0.75 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model kenshi_01_clipfix
```
