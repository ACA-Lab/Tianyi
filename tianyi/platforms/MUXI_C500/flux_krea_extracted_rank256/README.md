# FLUX Krea rank 256 on MetaX C500

The [Krea LoRA](https://huggingface.co/vafipas663/flux-krea-extracted-lora)
adapts [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev)
for text-to-image generation. The [A100 workflow](../../../models/flux_krea_extracted_rank256/workflow.json)
applies the rank-256 adapter to the BF16 transformer at strength 1.0 and
leaves the text encoders unchanged.

## Generate an image

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
C500 image downloads the weights from Hugging Face on first use. Set
`HF_TOKEN` to a token with access to FLUX.1-dev.

```sh
bash tianyi/platforms/MUXI_C500/flux_krea_extracted_rank256/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The workflow generates a 512 × 512 image in 20 Euler steps with the simple
schedule, CFG 1 and FLUX guidance 3.5.

## Evaluate

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100
prompts and seeds 42–141. The score averages single-object and two-object
accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_krea_extracted_rank256
```
