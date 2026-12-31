# LTX-Video 0.9.7 Depth IC-LoRA on Ascend 910B

The [workflow](../../../models/ltx097_depth_control/workflow.json) uses [Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) on CPU to turn the input image into a static depth clip. It downloads the [IC-LoRA](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7), distilled checkpoint and T5 encoder from Hugging Face and produces 17 frames at 896 × 512.

```bash
bash tianyi/platforms/Ascend_910B/ltx097_depth_control/run.sh \
    --image /workspace/tianyi/models/ltx097_depth_control/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 reference images. The ten dimensions averaged **0.692355** on 910B and **0.692225** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model ltx097_depth_control
```
