# HassanBlend 1.5.1.2 on MetaX C500

[HassanBlend 1.5.1.2](https://huggingface.co/hassanblend/HassanBlend1.5.1.2/tree/c03dc82fb1bda6becfeffbfbf70a6268a08169f4)
is a Stable Diffusion checkpoint for photorealistic images. The
[author’s example](https://huggingface.co/hassanblend/HassanBlend1.5.1.2/blob/c03dc82fb1bda6becfeffbfbf70a6268a08169f4/app.py)
uses the [MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse).
The FP16 pipeline generates 512 × 512 images with 25 PNDM steps and guidance 7.5.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the checkpoint and VAE from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/hassanblend_1_5_1_2/run.sh \
  --prompt 'a photo of a lakeside cabin in morning fog' --seed 42 \
  --output /outputs/cabin.png
```

C500 loads the [A100 configuration](../../../models/hassanblend_1_5_1_2/config.json)
and MSE VAE, then tiles the FP16 projections in the UNet.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with device seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hassanblend_1_5_1_2
```
