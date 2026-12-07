# Ton618 Only Stickers

Only Stickers is a LoRA for generating sticker-style illustrations with FLUX.1-dev. The C500 and A100 runs use BF16, scale 1.0, 20 FlowMatch Euler steps, shift 3.0 and guidance 3.5 for 512 × 512 images. Both use a device random generator and model CPU offload. [Published LoRA](https://huggingface.co/prithivMLmods/Ton618-Only-Stickers-Flux-LoRA/tree/e807d7f5734cfbdd019f659b8e2a86e1af7fd81c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to your allocated render node. The launcher downloads FLUX.1-dev from ModelScope and the LoRA from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_ton618_stickers/run.sh \
  --prompt 'a die-cut sticker of a cat wearing a space helmet' --seed 42 --output /outputs/sticker.png
```

Run the 100-prompt GenEval benchmark with the separate evaluator. The archived scores were 0.91875 on C500 and 0.94375 on A100. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_ton618_stickers
```
