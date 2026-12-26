# Scrappy-Doo LTX-2.3 Pixar Toon on MetaX C500

The [Pixar Toon LoRA](https://huggingface.co/Scrappy-Doo/LTX_2.3_Pixar_Toon_Style_LoRa)
adds a cartoon style to short videos generated from text. The
[A100 workflow](../../../models/scrappy_pixar_toon/workflow.json) combines
[LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) with the distilled
adapter at 0.5 and the style adapter at 1.0. The launcher downloads the
weights and [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2).

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node. Place the
[A100 lookup table](../pyramid_flow_sd3/README.md#inference) in `outputs/`
for the seven Euler ancestral CFG++ noise draws.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/scrappy_pixar_toon/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/toon.mp4
```

The sampler uses eight steps and CFG 4. The C500 loader limits audiovisual
weights to 32,804.05 MiB to match the A100 placement. The tiled CPU VAE
decodes 17 frames at 576 × 320. The video node requests 24 fps.

## Evaluation

Keep the same environment. The [VBench proxy](../../../../evaluation/vbench_t2v/README.md)
uses 15 prompts and seeds 42–56. The mean over 16 dimensions was **0.594043**
on C500 and **0.570459** on A100. These scores apply to the 17-frame clips.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model scrappy_pixar_toon
```
