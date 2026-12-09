# HRRZG Style on MetaX C500

HRRZG Style is a Stable Diffusion checkpoint for text-to-image illustration.
C500 shares the A100 model loader and inference code. Both platforms
use FP16 and 512 × 512 benchmark images, with 50 PNDM steps, guidance
7.5 and a CPU noise generator.
[Published checkpoint](https://huggingface.co/TheLastBen/hrrzg-style-768px/tree/1e89acb1c0faeb7878a589a7c2da979ffaa757f7)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated
render node. The launcher downloads the weights on first use.

```sh
bash tianyi/platforms/MUXI_C500/hrrzg_style/run.sh \
  --prompt 'an illustration of red cliffs overlooking the sea' --seed 42 \
  --output /outputs/hrrzg_style/cliffs.png
```

Run the same 100 GenEval prompts and seeds as A100.
Both platforms scored **0.6125**.
[GenEval dataset and results](../../../../evaluation/geneval/README.md)

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model hrrzg_style
```
