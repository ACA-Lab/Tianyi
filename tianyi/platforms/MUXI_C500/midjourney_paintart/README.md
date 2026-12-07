# Midjourney v4 PaintArt

Midjourney v4 PaintArt is a Stable Diffusion checkpoint for painterly images. C500 and A100 use the same published weights, including the FP16 VAE, and generate 512 × 512 images with 50 PNDM steps, guidance 7.5 and a CPU random generator. [Published weights](https://huggingface.co/ShadoWxShinigamI/Midjourney-v4-PaintArt/tree/a10c891136a5a489d2fb3e5f40a30225940dc0cf)

Use the shared C500 image with `MUXI_RENDER_DEVICE` set to your allocated render node. The launcher downloads the model from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/midjourney_paintart/run.sh --prompt 'an oil painting of a sailboat at dusk' --seed 42 --output /outputs/example.png
```

Run all 100 GenEval prompts and score the images with the separate evaluator. The archived scores were 0.66250 on C500 and 0.68125 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model midjourney_paintart
```
