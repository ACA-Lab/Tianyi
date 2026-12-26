# FALAI FLUX.2-dev Turbo Q8_0 on MetaX C500

FALAI Turbo is a text-to-image FLUX.2-dev checkpoint that generates a 768 × 768 image in eight denoising steps. C500 uses the A100 ComfyUI workflow, including Euler, the FLUX.2 scheduler, embedded guidance 4 and CPU-seeded noise. The first run downloads the pinned [merged Q8_0 checkpoint](https://huggingface.co/alb3530/Flux.2-dev-FALAI-Turbo-Merged-GGUF/tree/0db590119204d054fbc76e768e0f2d5f3729b731) and [scaled FP8 Mistral encoder and VAE](https://huggingface.co/Comfy-Org/Flux-2-Dev/tree/9630c1b4b6e690497ae0c19bb6b1b35d4ebedcb7).

## Inference

Build the shared image using the [C500 setup](../whitebox_cartoonizer/README.md) and set `MUXI_RENDER_DEVICE` to your card's render node.

```sh
bash tianyi/platforms/MUXI_C500/falai_flux2_dev_turbo_q8_0/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model falai_flux2_dev_turbo_q8_0
```

[GenEval100](../../../../evaluation/geneval/README.md) uses the same 100 prompts and seeds 42–141 as the A100 evaluation. Both accepted runs scored **0.99375**.
