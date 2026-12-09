# Marvel What If Diffusion on MetaX C500

Marvel What If Diffusion is a Stable Diffusion checkpoint for generating comic-style illustrations.
The C500 launcher shares the A100 inference code and weights. Both
platforms use FP16, 512 × 512 images, 50 PNDM steps, guidance 7.5
and CPU-seeded noise.
[Published checkpoint](https://huggingface.co/ItsJayQz/Marvel_WhatIf_Diffusion/tree/70f55f90c76eea72a14a5c08446959c53ec9580e)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/marvel_what_if_diffusion/run.sh \
  --prompt 'a comic illustration of a scientist in a quiet laboratory' --seed 42 \
  --output /outputs/marvel_what_if_diffusion/laboratory.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.54375**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model marvel_what_if_diffusion
```
