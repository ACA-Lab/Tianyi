# Syn-dragonsMY on MetaX C500

Syn-dragonsMY uses a conditional VAE to generate a 64 × 64 dragon egg from a shape, an RGB color and a seed. The decoder runs in FP32 on C500. The latent is drawn on the CPU with the same seed used by the reference implementation. The launcher downloads the [published VAE checkpoint](https://huggingface.co/Finisha-LLM/Syn-dragonsMY/tree/7536a6572aa4c5bb3ce0d5e19c6d498ce59d7e2f).

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/syn_dragons_my/run.sh \
  --shape oval --color '#C15427' --seed 42 --output /outputs/egg.png
```

The [control evaluation](../../../../evaluation/syn_dragons_control/README.md) tests 50 colors for each of two shapes and reports shape accuracy and RGB mean absolute error.

```sh
bash scripts/run_muxic500.sh -m evaluation.syn_dragons_control.evaluate_MUXIC500
```
