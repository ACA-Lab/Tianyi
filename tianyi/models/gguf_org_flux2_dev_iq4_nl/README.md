# FLUX.2-dev IQ4_NL

Load the publisher’s IQ4_NL transformer with ComfyUI-GGUF, the FP8 Mistral 3 Small encoder and the FLUX.2 VAE. The 768 × 768 graph uses Flux2Scheduler, 28 Euler steps and guidance 4. The archived evaluation split independent requests across four A100s with one image per GPU invocation. This launcher runs the same requests sequentially on one A100. [Transformer](https://huggingface.co/gguf-org/flux2-dev-gguf/tree/d8a7b1885ef216df68720cbeeec4e5bd76015263) · [Encoder and VAE](https://huggingface.co/Comfy-Org/Flux-2-Dev/tree/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7) · [Workflow](workflow.json)

```sh
bash tianyi/models/gguf_org_flux2_dev_iq4_nl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/gguf_org_flux2_dev_iq4_nl/bench.png
```

GenEval accepted 79/80 single-object images and 20/20 two-object images. Mean category accuracy was **0.99375**. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model gguf_org_flux2_dev_iq4_nl
```
