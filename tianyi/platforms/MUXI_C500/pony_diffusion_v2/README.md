# Pony Diffusion v2 on MetaX C500

Pony Diffusion v2 is a Stable Diffusion checkpoint for pony illustrations. C500 uses the A100 inference code and FP16 weights with 512 × 512 images, 50 requested PNDM steps, guidance 7.5, and a CPU random generator. It downloads the pinned checkpoint on first use. [Pony Diffusion v2 weights](https://huggingface.co/AstraliteHeart/pony-diffusion-v2/tree/d0637b00d34c60c722f6a2ca1d4ca2f1f1dd5b78)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/pony_diffusion_v2/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/pony.png
```

## Evaluation

The 100-prompt GenEval run scored **0.65625** on C500 and **0.6625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion_v2
```
