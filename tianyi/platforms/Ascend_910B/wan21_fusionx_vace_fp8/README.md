# Wan2.1 FusionX VACE FP8 on Ascend 910B

ComfyUI loads the [FP8 checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE/tree/600d23880cccace571c9f8d03bb884c3066890ea) in FP16. Each clip has 53 frames at 832 × 480 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_fusionx_vace_fp8/run.sh \
    --image /workspace/tianyi/models/wan21_fusionx_vace_fp8/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.861242** on 910B and **0.841624** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_fusionx_vace_fp8
```
