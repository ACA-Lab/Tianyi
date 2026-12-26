# Sygil Diffusion on MetaX C500

Sygil Diffusion is a fine-tuned Stable Diffusion checkpoint for text-to-image generation.
The C500 launcher shares the A100 inference code. Both platforms use
an FP16 text encoder and U-Net, with the bundled VAE decoding in FP32.
The benchmark uses 512 × 512 output, 50 Euler steps, guidance 7.5 and
a CPU noise generator.
[Published checkpoint](https://huggingface.co/Sygil/Sygil-Diffusion/tree/75d3a90517684db7100bb912e2cd95a87e5ae82a)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/sygil_diffusion/run.sh \
  --prompt 'environment art, a stone bridge above a wooded valley' --seed 42 \
  --output /outputs/sygil_diffusion/bridge.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.625**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sygil_diffusion
```
