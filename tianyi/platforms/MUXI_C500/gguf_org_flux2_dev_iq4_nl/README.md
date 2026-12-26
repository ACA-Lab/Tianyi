# FLUX.2-dev IQ4_NL on MetaX C500

This text-to-image workflow pairs the [IQ4_NL transformer](https://huggingface.co/gguf-org/flux2-dev-gguf)
with the [FP8 Mistral 3 Small encoder and FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Dev).
The first run downloads all three files from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to your card's render node. C500 runs the
[A100 workflow](../../../models/gguf_org_flux2_dev_iq4_nl/workflow.json)
with ComfyUI-GGUF and dynamic VRAM management disabled. The sampler uses
28 Euler steps, guidance 4 and a CPU generator to produce a 768 × 768 image.

```sh
bash tianyi/platforms/MUXI_C500/gguf_org_flux2_dev_iq4_nl/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. The GPU detector accepted 79/80 single-object and 20/20
two-object images. Mean category accuracy was **0.99375** on both platforms.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model gguf_org_flux2_dev_iq4_nl
```
