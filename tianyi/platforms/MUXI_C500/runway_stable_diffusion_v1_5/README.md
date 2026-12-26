# Runway Stable Diffusion v1.5 on MetaX C500

Runway Stable Diffusion v1.5 generates images from text prompts. The C500 runner loads the same FP16 Diffusers snapshot used for A100 acceptance. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5, and a CPU random generator. [Published weights](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the weights from Hugging Face. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/runway_stable_diffusion_v1_5/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/sd15.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#runway-stable-diffusion-v15-on-c500)
uses the first 100 prompts and CPU seeds 42–141. The C500 and A100 runs
each scored **0.65625** with the text encoder from the same SD 1.5 snapshot.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model runway_stable_diffusion_v1_5
```
