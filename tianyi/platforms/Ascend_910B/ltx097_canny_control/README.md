# LTX-Video 0.9.7 Canny IC-LoRA on Ascend 910B

The [workflow](../../../models/ltx097_canny_control/workflow.json) extracts Canny edges from a repeated crop of the input image. It downloads the [IC-LoRA](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-canny-13b-0.9.7), distilled checkpoint and T5 encoder from Hugging Face and produces 17 frames at 896 × 512.

```bash
bash tianyi/platforms/Ascend_910B/ltx097_canny_control/run.sh \
    --image /workspace/tianyi/models/ltx097_canny_control/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 reference images. The ten dimensions averaged **0.714110** on 910B and **0.713318** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx097_canny_control
```
