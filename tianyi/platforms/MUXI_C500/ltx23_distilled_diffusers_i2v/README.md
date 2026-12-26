# LTX-2.3 Distilled I2V on MetaX C500

LTX-2.3 Distilled animates a single reference image using a text prompt. The BF16 pipeline generates 121 frames at 768 × 512 and 24 fps using the eight distilled sigmas, guidance 1 and sequential CPU offload. The image conditions the first frame at full strength. [Published checkpoint](https://huggingface.co/diffusers/LTX-2.3-Distilled-Diffusers/tree/432e0d3c2d1769aaa4d295f9243f7062bf6b47ee)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bear.jpg](../../../models/ltx23_distilled_diffusers_i2v/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/ltx23_distilled_diffusers_i2v/run.sh \
  --image /workspace/tianyi/models/ltx23_distilled_diffusers_i2v/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/ltx23.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 clips with the same public images, prompts and seeds as A100. The archived ten-dimension mean was 0.814395 on C500 and 0.814110 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model ltx23_distilled_diffusers_i2v
```
