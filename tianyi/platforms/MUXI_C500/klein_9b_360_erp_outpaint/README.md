# FLUX.2 Klein 9B 360° outpainting on MetaX C500

The [panorama LoRA](https://huggingface.co/nomadoor/flux-2-klein-9B-360-erp-outpaint-lora)
extends a projected image into a 360° equirectangular panorama. The C500 launcher
uses the [A100 workflow](../../../models/klein_9b_360_erp_outpaint/workflow.json)
with LoRA strength 0.9, 20 Euler steps, the simple schedule and CFG 5.

## Inference

[Build the shared image and select one card](../README.md#setup).
Accept the [FLUX.2 Klein Base 9B FP8 terms](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8)
and set `HF_TOKEN` for the first download.

Example input · [room-panorama-condition.png](../../../models/klein_9b_360_erp_outpaint/room-panorama-condition.png)

```sh
bash tianyi/platforms/MUXI_C500/klein_9b_360_erp_outpaint/run.sh \
  --image /workspace/tianyi/models/klein_9b_360_erp_outpaint/room-panorama-condition.png \
  --seed 42 \
  --prompt 'Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama (2:1). Keep the horizon level. Match left and right edges.' \
  --output /outputs/panorama.png
```

## Evaluation

The [ImgEdit ERP evaluation](../../../../evaluation/imgedit_erp/README.md)
projects 50 source images onto green canvases and scores the completed panoramas.

```sh
python3 -m evaluation.imgedit_erp.evaluate_MUXIC500 --model klein_9b_360_erp_outpaint
```
