# Shakker FLUX Dark Fantasy on MetaX C500

[Dark Fantasy](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Dark-Fantasy)
is a LoRA for generating fantasy characters and creatures with
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev).
The [shared configuration](../../../models/shakker_flux_dark_fantasy/config.json)
uses LoRA strength 0.8, FP16, 28 FlowMatch Euler steps and guidance 3.5.
A100 and C500 both produce 1024 × 1024 images from unmodified prompts.

## Inference

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).
The launcher downloads the base model from ModelScope and the adapter
from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_dark_fantasy/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_dark_fantasy/bench.png
```

## Evaluation

Generate one image for each of the first 100 [GenEval prompts](../../../../evaluation/geneval/README.md).
The CPU evaluator reports the mean of the single-object and two-object
accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_dark_fantasy
```
