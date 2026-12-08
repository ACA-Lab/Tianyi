# FLUX Film Portrait LoRA on MetaX C500

Film Portrait applies a film photography look to FLUX.1-dev images. Both platforms
use BF16 at 768 × 1024, with 24 steps, guidance 3.5 and the same per-image seed.
The C500 runner reconstructs the initial CUDA Philox draw on the host.
[Adapter](https://huggingface.co/Shakker-Labs/FilmPortrait/tree/74f498f944141287e7a8e62c85c66ac85e7df34f) ·
[Base checkpoint](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)

Build the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated render node.
The runner downloads the public checkpoints on first use.

```sh
bash tianyi/platforms/MUXI_C500/shakker_film_portrait/run.sh \
  --prompt 'a portrait of a cyclist at a train station' --seed 42 --output /outputs/portrait.png
```

The 100-prompt GenEval run scored **0.76875** on C500 and **0.775** on A100. Both
platforms use the same prompts, seeds and category averages. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_film_portrait
```
