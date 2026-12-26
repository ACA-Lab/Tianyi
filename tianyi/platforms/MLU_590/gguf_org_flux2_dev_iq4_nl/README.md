# FLUX.2-dev IQ4_NL on MLU590

The [IQ4_NL checkpoint](https://huggingface.co/gguf-org/flux2-dev-gguf/tree/d8a7b1885ef216df68720cbeeec4e5bd76015263) stores the FLUX.2-dev transformer in GGUF format. The first run downloads it along with [the FP8 Mistral text encoder and FLUX.2 VAE](https://huggingface.co/Comfy-Org/Flux-2-Dev/tree/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7/split_files) from Hugging Face.

## Inference

The A100 and MLU590 workflows share a 768 × 768 canvas, 28 Euler steps and guidance 4. The MLU server stages weights in pinned host memory for asynchronous transfers to the card.

```sh
bash tianyi/platforms/MLU_590/gguf_org_flux2_dev_iq4_nl/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/flux2-iq4/bench.png
```

## GenEval

The [100-prompt evaluation](../../../../evaluation/geneval/README.md) uses seeds 42 through 141. The MLU590 run scored **1.00000** with the CPU detector. The A100 reference scored **0.99375** with the CUDA detector.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model gguf_org_flux2_dev_iq4_nl
```
