# Vintedois Diffusion v0.1 on MetaX C500

Vintedois is a Stable Diffusion model trained to generate images from short prompts. C500 shares the A100 inference entry point and uses the original FP16 weights, 512 × 512 pixels, 50 PNDM steps, guidance 7.5, and a CPU generator. [Vintedois weights](https://huggingface.co/22h/vintedois-diffusion-v0-1/tree/69a0886380052da9cbae1573c864d91752725dc9)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads the pinned checkpoint into the Hugging Face cache. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/vintedois_diffusion_v0_1/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The same 100 GenEval prompts produced mean category accuracies of **0.66875** on C500 and **0.65** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model vintedois_diffusion_v0_1
```
