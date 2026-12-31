# LTX-Video 0.9.8 13B Distilled on Ascend 910B

The [checkpoint and spatial upscaler](https://huggingface.co/Lightricks/LTX-Video/tree/8984fa25007f376c1a299016d0957a37a2f797bb) and T5 encoder download on first use. Both passes of the [workflow](../../../models/ltx_video_098_13b_distilled/workflow.json) use the same seed. The output has 97 frames at 1280 × 852 and 24 fps.

```bash
bash tianyi/platforms/Ascend_910B/ltx_video_098_13b_distilled/run.sh \
    --image /workspace/tianyi/models/ltx_video_098_13b_distilled/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The ten dimensions averaged **0.870335** on 910B and **0.868801** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx_video_098_13b_distilled
```
