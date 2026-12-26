# Shakker FLUX Text Poster on MetaX C500

[Text Poster](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Text-Poster)
is a LoRA for designing posters with lettering. It runs on
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
in FP16. The [shared settings](../../../models/shakker_flux_text_poster/config.json)
produce 1024 × 1024 images with 28 FlowMatch Euler steps and guidance 3.5.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads the
base model from ModelScope and the adapter from Hugging Face. Include
`text poster` in the prompt to activate the style.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_text_poster/run.sh \
  --prompt 'text poster, the words "NIGHT TRAIN" above a moonlit railway' \
  --seed 42 --output /outputs/shakker_flux_text_poster/poster.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged and one CPU seed per image, starting at 42.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_text_poster
```
