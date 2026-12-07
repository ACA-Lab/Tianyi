# Hitokomoru Diffusion v2 on MetaX C500

Hitokomoru Diffusion v2 generates anime illustrations. C500 and A100 use the same FP16 weights and autocast settings, with 512 × 728 images, 50 DPM-Solver++ steps, guidance 12, and a seeded GPU generator. The shared configuration preserves the negative prompt used for acceptance.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned Diffusers weights on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Hitokomoru Diffusion v2 weights](https://huggingface.co/Linaqruf/hitokomoru-diffusion-v2/tree/409f85492965294c11add87d630ce37d53a24e69)

```sh
bash tianyi/platforms/MUXI_C500/hitokomoru_diffusion_v2/run.sh \
  --prompt 'an anime illustration of a baker opening a shop at dawn' --seed 42 --output /outputs/baker.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.33125** on C500 and **0.32500** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hitokomoru_diffusion_v2
```
