# Waifu Diffusion v1.4 E1 on MetaX C500

Waifu Diffusion v1.4 E1 is a text-to-image model for anime artwork. It uses the published E1 checkpoint with FP16 denoising and an FP32 VAE. Both platforms generate 512 × 512 images with 50 PNDM steps, v-prediction, guidance 7.5 and a CPU generator. [Author weights](https://huggingface.co/hakurei/waifu-diffusion-v1-4/blob/6b239e9a5f0cdeba45131cde0fade1753179da4f/wd-1-4-anime_e1.ckpt) · [Sampling settings](../../../models/waifu_diffusion_v1_4/config.json)

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)

```sh
bash tianyi/platforms/MUXI_C500/waifu_diffusion_v1_4/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/waifu.png
```

The C500 evaluator runs GenEval on the GPU to reproduce the archived detector decisions. Both platforms scored **0.00625** on the same 100 prompts. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model waifu_diffusion_v1_4
```
