# lllyasviel FLUX.1 Dev Q4_K_S on MetaX C500

This [FLUX.1 Dev checkpoint](https://huggingface.co/lllyasviel/FLUX.1-dev-gguf)
uses a Q4_K_S quantized transformer to generate images from text.
The runner uses the [A100 workflow](../../../models/lllyasviel_flux_dev_q4_k_s/workflow.json)
with BF16 sampling and zeroed negative conditioning.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md#inference)
and set `MUXI_RENDER_DEVICE` to your assigned render node. The first run
downloads the GGUF weights, CLIP-L, T5-XXL and the FLUX autoencoder from
Hugging Face. Accept the [FLUX.1 Dev terms](https://huggingface.co/black-forest-labs/FLUX.1-dev)
and set `HF_TOKEN` for the autoencoder.

```sh
bash tianyi/platforms/MUXI_C500/lllyasviel_flux_dev_q4_k_s/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) generates one 1024 × 1024
image per prompt with seeds 42–141. The sampler uses 28 Euler steps, the
simple schedule, CFG 1 and FLUX guidance 3.5.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model lllyasviel_flux_dev_q4_k_s
```
