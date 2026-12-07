# Min Illust Background Diffusion on MetaX C500

Min Illust Background Diffusion is a Stable Diffusion fine-tune for painted illustration backgrounds. C500 and A100 use the same checkpoint with an FP16 text encoder and UNet and an FP32 VAE decoder. Both generate 512 × 512 images with 50 PNDM steps, guidance 7.5, and a seeded CPU generator.

## Inference

Build the shared C500 image and select a render node. The launcher downloads the checkpoint and the pinned Stable Diffusion 1.5 configuration on first use. [C500 setup](../whitebox_cartoonizer/README.md) · [Min Illust checkpoint](https://huggingface.co/ProGamerGov/Min-Illust-Background-Diffusion/tree/b7cb02a707efcbe2a6d95c590fa484c900661ecd)

```sh
bash tianyi/platforms/MUXI_C500/min_illust_background_diffusion/run.sh \
  --prompt 'sjh style, a quiet hillside village at dusk' --seed 42 --output /outputs/village.png
```

## Evaluation

The 100-prompt GenEval acceptance run scored **0.62500** on C500 and **0.60000** on A100. [GenEval evaluation](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model min_illust_background_diffusion
```
