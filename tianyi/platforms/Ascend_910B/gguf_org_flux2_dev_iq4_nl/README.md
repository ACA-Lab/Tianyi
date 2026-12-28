# FLUX.2-dev IQ4_NL on Ascend 910B

The runner downloads the [IQ4_NL transformer](https://huggingface.co/gguf-org/flux2-dev-gguf) and the [FP8 Mistral encoder and VAE](https://huggingface.co/Comfy-Org/Flux-2-Dev). The 768 × 768 workflow uses 28 Euler steps and guidance 4.

```bash
bash tianyi/platforms/Ascend_910B/gguf_org_flux2_dev_iq4_nl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model gguf_org_flux2_dev_iq4_nl
```
