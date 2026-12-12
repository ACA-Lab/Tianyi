# Pixel Art Style for Z-Image-Turbo on MetaX C500

The [Pixel Art Style LoRA](https://huggingface.co/tarn59/pixel_art_style_lora_z_image_turbo/tree/0a5092d1619664d94a5a36784f92db84b3ae62bd)
gives [Z-Image-Turbo](https://huggingface.co/Tongyi-MAI/Z-Image-Turbo/tree/f332072aa78be7aecdf3ee76d5c247082da564a6)
a pixel art style. For custom images, start the prompt with
`Pixel art style.` as the author recommends.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run
downloads the base model and LoRA from Hugging Face. Both platforms
use [the same settings](../../../models/pixel_art_z_image_turbo/config.json)
for BF16 inference with model CPU offload, LoRA scale 1, 512 × 512
images, eight steps and guidance 0.

```sh
bash tianyi/platforms/MUXI_C500/pixel_art_z_image_turbo/run.sh \
  --prompt 'Pixel art style. A park bench at sunset' --seed 42 --output /outputs/bench.png
```

## Evaluation

Generate and score one image for each of the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md).
Both platforms use the original prompts without a trigger phrase
and a CPU generator with seeds 42–141.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pixel_art_z_image_turbo
```
