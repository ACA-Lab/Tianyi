# SDXL Flash on MetaX C500

SDXL Flash is a text-to-image checkpoint based on Stable Diffusion XL. The shared A100 and C500 settings use FP16 weights, 50 DPM-Solver singlestep iterations, guidance 7.5 and a seeded CPU generator at 512 × 512. [Published checkpoint](https://huggingface.co/sd-community/sdxl-flash/tree/e34c99ffd7d7e8da501fef94e7119f65dd8ee542)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

```sh
bash tianyi/platforms/MUXI_C500/sdxl_flash/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/sdxl_flash/bench.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.8000 on both platforms across the frozen 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sdxl_flash
```
