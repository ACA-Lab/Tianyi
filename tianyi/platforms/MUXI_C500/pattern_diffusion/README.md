# Pattern Diffusion on MetaX C500

[Pattern Diffusion](https://huggingface.co/Arrexel/pattern-diffusion/tree/89dbf0d25ec8621d880bfa07edf8275cb1e176d6)
generates seamless 1024 × 1024 textures from text. The FP16 pipeline uses
50 DDPM steps, guidance 7.5 and a CPU generator. It rolls the latents by
64 pixels along both axes for the first 40 steps, then switches the UNet
and VAE to circular padding after step 41. The C500 launcher enables
deterministic convolution and matrix multiplication.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the allocated card. The first run downloads the model
from Hugging Face.

```sh
tianyi/platforms/MUXI_C500/pattern_diffusion/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores the first 100 prompts
with seeds 42–141. The CPU detector gives a mean category accuracy of
0.19375 on both C500 and A100.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model pattern_diffusion
```
