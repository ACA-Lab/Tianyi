# Evt V3 on MetaX C500

Evt V3 is a Stable Diffusion checkpoint for text-to-image generation. C500 and A100 use the same FP16 text encoder and UNet, with FP32 VAE decoding. Both generate 512 × 512 images with 50 DDIM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Evt V3 weights](https://huggingface.co/haor/Evt_V3/tree/7c7acce57a0e5fc45f96c35a0061010cfb8e844f)

```sh
bash tianyi/platforms/MUXI_C500/evt_v3/run.sh \
  --prompt 'an illustration of a blue bicycle beside a cafe' --seed 42 --output /outputs/cafe.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.59375** on C500 and **0.60625** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model evt_v3
```
