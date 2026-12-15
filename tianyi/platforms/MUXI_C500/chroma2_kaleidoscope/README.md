# Chroma2 Kaleidoscope on MetaX C500

[Chroma2 Kaleidoscope](https://huggingface.co/lodestones/Chroma2-Kaleidoscope)
generates a 768 × 768 image from a text prompt. It uses the BF16 Qwen3-4B
encoder and [FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Klein-4B).

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run
downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/chroma2_kaleidoscope/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

The [A100 workflow](../../../models/chroma2_kaleidoscope/workflow.json)
uses 20 Euler steps, Flux2Scheduler and guidance 3.5.
On C500, query and key normalization computes the mean square in FP32
and rounds to BF16 before applying the learned scale.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141 for
the first 100 prompts. The overall score averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model chroma2_kaleidoscope
```
