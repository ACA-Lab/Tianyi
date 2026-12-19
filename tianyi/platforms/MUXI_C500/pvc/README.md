# PVC v2 on MetaX C500

[PVC v2](https://huggingface.co/p1atdev/pvc/tree/4b8b034003f1bce987c1865e3010bf6eefcf7d1a) is a Waifu Diffusion fine-tune for generating images of collectible figurines. The first run downloads the text encoder, U-Net and VAE from Hugging Face. All three run in FP16.

## Inference

[Build the shared C500 image and select a card](../README.md#setup). Prepare the [CPU square-root table](../pixel_art_xl/README.md#inference) once and place `a100-sqrt.bin` in `outputs/` to match A100 noise levels.

```sh
bash tianyi/platforms/MUXI_C500/pvc/run.sh \
  --prompt 'a miniature ceramic fox on a wooden shelf' --seed 42 \
  --output /outputs/fox.png
```

The [author's examples](https://huggingface.co/p1atdev/pvc/blob/4b8b034003f1bce987c1865e3010bf6eefcf7d1a/README.md) use 20 DPM++ 2M Karras steps and guidance 7. Both platforms used these settings with eager CLIP attention and an empty negative prompt.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#pvc-v2-on-metax-c500) generates one 512 × 512 image for each of the 553 prompts with CPU seeds 42–594.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pvc --full
```
