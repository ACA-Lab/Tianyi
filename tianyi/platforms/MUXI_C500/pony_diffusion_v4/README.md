# Pony Diffusion v4 on MetaX C500

Pony Diffusion v4 is a Stable Diffusion checkpoint for pony illustrations. C500 uses the A100 inference code and FP16 weights with 512 × 512 images, 50 requested PNDM steps, guidance 7.5, and a CPU random generator. The runner downloads the pinned checkpoint on first use. [Pony Diffusion v4 weights](https://huggingface.co/AstraliteHeart/pony-diffusion-v4/tree/4156bc09b1f63d583ece5869c1e9f66a6a1ec771)

## Inference

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node. [C500 setup](../whitebox_cartoonizer/README.md)

```sh
bash tianyi/platforms/MUXI_C500/pony_diffusion_v4/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/pony.png
```

## Evaluation

The 100-prompt GenEval run scored **0.6625** on C500 and **0.64375** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pony_diffusion_v4
```
