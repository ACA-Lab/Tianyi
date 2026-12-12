# SvenN SDXL Emoji on MetaX C500

[SvenN SDXL Emoji](https://huggingface.co/SvenN/sdxl-emoji)
draws emoji with [SDXL Base 1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).
The runner downloads the FP16 base, loads the LoRA at strength 0.8 and installs
the two trigger tokens in both text encoders.

## Inference

[Set up the shared C500 image](../whitebox_cartoonizer/README.md) and pass
a subject. The runner adds the emoji trigger to the prompt.

```sh
bash tianyi/platforms/MUXI_C500/svenn_sdxl_emoji/run.sh \
  --prompt "a sunflower" --seed 42 --output /outputs/sunflower.png
```

The [sampling settings](../../../models/svenn_sdxl_emoji/config.json) use
512 × 512 pixels, 50 Euler steps, guidance 7.5 and a CPU generator.
The negative prompt is empty.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts
with seeds 42–141. Both platforms used the activated LoRA for the comparison.
They scored **0.625** with 68 of 80 single-object images and 8 of 20
two-object images correct.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model svenn_sdxl_emoji
```
