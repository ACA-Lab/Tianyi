# XLabs FLUX Anime LoRA on MetaX C500

The [XLabs Anime LoRA](https://huggingface.co/XLabs-AI/flux-lora-collection/tree/9ddb42ad970b5d31f50ac02d223adea81413ba4c) adds an anime style to images generated from text. The runner downloads the converted adapter `anime_lora_comfy_converted.safetensors` from Hugging Face and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope.

## Inference

Select your allocated render node with `MUXI_RENDER_DEVICE` and run from the repository root.

~~~bash
bash tianyi/platforms/MUXI_C500/xlabs_flux_lora_anime/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
~~~

The A100 and C500 runs use BF16 with model CPU offload, 20 steps, guidance 3.5 and 512 × 512 output. The author's 1024 × 1024 X-Flux example uses the original adapter with an FP8 base.

## Evaluation

[GenEval](../../../../evaluation/geneval/) scores the first 100 prompts with seeds 42 through 141. The overall score averages the single-object and two-object accuracies.

~~~bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model xlabs_flux_lora_anime
~~~
