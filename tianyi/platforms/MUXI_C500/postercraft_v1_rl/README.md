# PosterCraft v1 RL

PosterCraft uses Qwen3-8B to rewrite a poster prompt before generating an image with its BF16 FLUX transformer. C500 and A100 use the author's live prompt rewriter, model CPU offload, 832 × 1216 output, 28 steps, and guidance 3.5. The request seed controls the FLUX generator. [Checkpoint](https://huggingface.co/PosterCraft/PosterCraft-v1_RL/tree/236201596c059a90c7396ef6dfac4ae81b2db0ac) · [Author source and license](https://github.com/Ephemeral182/PosterCraft/tree/27ebc27b53100cec8889a223d8b03c2448540d39)

Build the shared C500 image and select the assigned render node. The launcher downloads the public assets for both models. [C500 setup](../whitebox_cartoonizer/README.md)

```bash
bash tianyi/platforms/MUXI_C500/postercraft_v1_rl/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/poster.png
```

GenEval uses the first 100 prompts with seeds 42 through 141. The accepted C500 run scored **0.900** with 80/80 single-object and 16/20 two-object prompts correct. [Evaluation protocol](../../../../evaluation/geneval/README.md)

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model postercraft_v1_rl
```
