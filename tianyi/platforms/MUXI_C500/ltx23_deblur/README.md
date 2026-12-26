# LTX-2.3 IC-LoRA Deblur on MetaX C500

[Deblur](https://huggingface.co/Lightricks/LTX-2.3-22b-IC-LoRA-Deblur)
restores detail in a defocused video using a sequence of blurred frames
and a text description. The [A100 workflow](../../../models/ltx23_deblur/workflow.json)
uses 50 Euler steps with the normal schedule, CFG 4 and seed 1106.
The distilled LoRA runs at strength 0.5 and Deblur at 1.0.

## Inference

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. The launcher
downloads [LTX-2.3 22B dev](https://huggingface.co/Lightricks/LTX-2.3),
both LoRAs and the [Gemma text encoder](https://huggingface.co/Comfy-Org/ltx-2).

Run from the
repository root to write `outputs/deblurred.mp4`.

Example input · [blurred-frames](../../../models/ltx23_deblur/blurred-frames/)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_deblur/run.sh \
  --guides /workspace/tianyi/models/ltx23_deblur/blurred-frames \
  --prompt 'Remove spatial defocus while preserving the shot and motion.' \
  --output /outputs/deblurred.mp4
```

## Evaluation

The [Big Buck Bunny diagnostic](../../../../evaluation/bbb_deblur/README.md)
compares five restored clips and their blurred inputs to the clean frames
using RGB PSNR and SSIM.

```sh
python3 -m evaluation.bbb_deblur.evaluate_MUXIC500 --model ltx23_deblur
```
