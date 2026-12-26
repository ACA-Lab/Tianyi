# LCM Dreamshaper v7

LCM Dreamshaper v7 is a latent consistency model distilled from Dreamshaper for text-to-image generation. The shared loader downloads the Diffusers checkpoint from Hugging Face. [Published checkpoint](https://huggingface.co/SimianLuo/LCM_Dreamshaper_v7/tree/a85df6a8bd976cdd08b4fd8f3b73f229c9e54df5)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/lcm_dreamshaper_v7/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/lcm-dreamshaper.png
```

The separate GenEval evaluator uses the same 100 prompts, FP16 text encoding and denoising, FP32 VAE decoding, 50 LCM steps, guidance 7.5, 512 × 512 resolution and CPU seeds 42–141 on both platforms. With the same scorer, the archived images scored 0.7625 on C500 and 0.7875 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lcm_dreamshaper_v7
```
