# LTX-Video 0.9.7 Depth IC-LoRA on Ascend 910B

[Depth Anything V2](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf) computes a single depth map on CPU for all 17 frames (896 × 512). The [workflow](../../../models/ltx097_depth_control/workflow.json) downloads [LTX-Video 13B dev](https://huggingface.co/Lightricks/LTX-Video), [IC-LoRA](https://huggingface.co/Lightricks/LTX-Video-ICLoRA-depth-13b-0.9.7) and [T5](https://huggingface.co/comfyanonymous/flux_text_encoders) from Hugging Face.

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
