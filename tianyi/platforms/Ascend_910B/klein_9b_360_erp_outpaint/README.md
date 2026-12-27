# FLUX.2 Klein 9B 360° outpainting on Ascend 910B

The runner downloads [Klein Base 9B FP8](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-9b-fp8) and the [360° LoRA](https://huggingface.co/nomadoor/flux-2-klein-9B-360-erp-outpaint-lora). Start with a 2048×1024 canvas and mark the area to fill in green.

```bash
bash tianyi/platforms/Ascend_910B/klein_9b_360_erp_outpaint/run.sh \
  --image /workspace/tianyi/models/klein_9b_360_erp_outpaint/room-panorama-condition.png \
  --prompt 'Fill the green spaces according to the image. Outpaint as a seamless 360 equirectangular panorama (2:1). Keep the horizon level. Match left and right edges.' \
  --seed 42 --output /outputs/panorama.png
```

Evaluation projects 50 [ImgEdit](../../../../evaluation/imgedit_erp/) images onto the canvas using a 30° horizontal field of view.

```bash
python3 -m evaluation.imgedit_erp.evaluate_ascend910b --model klein_9b_360_erp_outpaint
```
