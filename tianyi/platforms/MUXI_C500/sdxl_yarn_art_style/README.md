# SDXL Yarn Art Style on MetaX C500

SDXL Yarn Art Style applies a LoRA to SDXL Base 1.0 to create knitted and crocheted illustrations. C500 and A100 use the same FP16 base and VAE, the unfused adapter at its default scale, and 50 Euler steps at 512 × 512 with guidance 7.5. Both use a seeded CPU generator and leave the negative prompt unset.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the pinned base and adapter on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0/tree/462165984030d82259a11f4367a4eed129e94a7b) · [Yarn Art Style adapter](https://huggingface.co/Norod78/SDXL-YarnArtStyle-LoRA/tree/8432348c36eb709d29f2a79520c64245ef371085)

```sh
bash tianyi/platforms/MUXI_C500/sdxl_yarn_art_style/run.sh \
  --prompt 'a yarn sculpture of a fox under a pine tree' --seed 42 --output /outputs/yarn-fox.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.74375** on C500 and **0.77500** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_yarn_art_style
```
