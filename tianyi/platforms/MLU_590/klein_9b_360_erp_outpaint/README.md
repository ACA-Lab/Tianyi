# FLUX.2 Klein Base 9B 360° ERP Outpaint on MLU590

[This LoRA](https://huggingface.co/nomadoor/flux-2-klein-9B-360-erp-outpaint-lora)
extends a projected photo into a 360° panorama. The MLU entry uses the A100
workflow's FP8 base and LoRA strength 0.9. It runs 20 Euler steps with the
simple schedule and CFG 5.

## Inference

Accept the terms for [Klein Base 9B](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9B)
and its [FP8 checkpoint](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8),
then set `HF_TOKEN` for the first download. Build the
[shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [room-panorama-condition.png](../../../models/klein_9b_360_erp_outpaint/room-panorama-condition.png)

```sh
bash tianyi/platforms/MLU_590/klein_9b_360_erp_outpaint/run.sh \
  --image /workspace/tianyi/models/klein_9b_360_erp_outpaint/room-panorama-condition.png \
  --seed 42 --output /outputs/panorama.png \
  --prompt 'Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama (2:1). Keep the horizon level. Match left and right edges.'
```

## Evaluation

The benchmark downloads 50 ImgEdit photos and projects each onto a green
canvas with a 30° horizontal field of view. The judge compares each panorama
with its projected reference and the outpainting instruction.

```sh
python3 evaluation/imgedit_erp/evaluate_MLU590.py --model klein_9b_360_erp_outpaint
```
