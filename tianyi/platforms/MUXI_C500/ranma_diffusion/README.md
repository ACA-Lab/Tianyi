# Ranma Diffusion on MetaX C500

Ranma Diffusion is a fine-tuned Stable Diffusion checkpoint for late
1980s and early 1990s anime-style illustrations. C500 shares the A100
inference code. Both use 512 × 512 output, FP16, 50 PNDM steps,
guidance 7.5 and a CPU noise generator.
[Published checkpoint](https://huggingface.co/tashachan28/ranma_diffusion/tree/ac05508a09239607526a61ffcbe5c9482ffff635)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/ranma_diffusion/run.sh \
  --prompt '80sanimestyle, a bicycle beside a riverside path' --seed 42 \
  --output /outputs/ranma_diffusion/bicycle.png
```

Run the same 100 GenEval prompts and seeds as A100.
C500 scored **0.76875** and A100 scored **0.76250**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ranma_diffusion
```
