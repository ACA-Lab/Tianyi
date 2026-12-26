# LTX-Video 0.9.7 Canny IC-LoRA (M001118)

[Canny IC-LoRA](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-canny-13b-0.9.7/tree/e825277b39299c0fa0205a271b5620f16aac8a7a) guides LTX-Video with edges from a reference image. The [shared workflow](../../../models/ltx097_canny_control/workflow.json) uses a 906 × 512 crop saved as a quality-95 JPEG. FFmpeg repeats the JPEG for 17 frames. The first sampling pass outputs 896 × 512 video at 24 fps.

Example input · [bear.jpg](../../../models/ltx097_canny_control/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/ltx097_canny_control/run.sh \
  --image /workspace/tianyi/models/ltx097_canny_control/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx-canny.mp4
```

The [VBench I2V evaluation](../../../../evaluation/vbench_i2v/README.md) uses 15 reference images with seeds 42–56. The static-control proxy averaged **0.734068** across ten dimensions on MLU590.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model ltx097_canny_control
```
