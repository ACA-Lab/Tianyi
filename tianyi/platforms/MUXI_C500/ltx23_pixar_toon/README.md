# LTX-2.3 Pixar Toon on MetaX C500

The [Pixar Toon LoRA](https://huggingface.co/vrgamedevgirl84/LTX_2.3_Pixar_Toon_Style_LoRa)
gives [LTX-2.3](https://huggingface.co/Lightricks/LTX-2.3) a stylized 3D look.
The [A100 workflow](../../../models/ltx23_pixar_toon/workflow.json) uses eight
Euler ancestral CFG++ steps, CFG 4 and a style strength of 1. Each MP4 contains
17 frames at 576 × 320 and 24 fps, with the generated audio.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your allocated render node. Run from the
repository root. The launcher downloads the model, both LoRAs and the
[Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2) on first use.

```sh
tianyi/platforms/MUXI_C500/ltx23_pixar_toon/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 \
  --output /outputs/ltx23_pixar_toon/sample.mp4
```

## Evaluation

Run the [VBench evaluation](../../../../evaluation/vbench_t2v/README.md) to
generate one clip per prompt and average 16 dimensions on the CPU.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model ltx23_pixar_toon
```
