# Analog Diffusion on MetaX C500

Analog Diffusion is a Stable Diffusion checkpoint for generating
film-style photographs. C500 uses the same weights and inference code
as A100. Both platforms use FP16, 512 × 512 output, 50 PNDM steps,
guidance 7.5 and a CPU noise generator.
[Published checkpoint](https://huggingface.co/wavymulder/Analog-Diffusion/tree/211449c273875dedc683fdb5a95d8a0ff9d76484)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/analog_diffusion/run.sh \
  --prompt 'analog style, a photograph of a bench in a park' --seed 42 \
  --output /outputs/analog_diffusion/bench.png
```

Run the same 100 GenEval prompts and seeds as A100. Both platforms
scored **0.6125**. [GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model analog_diffusion
```
