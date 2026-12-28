# Wan2.1 FusionX VACE Q6_K

Animate a reference image on one 910B. The runner downloads the [FusionX VACE checkpoint](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE-GGUF), [text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1).

```bash
bash tianyi/platforms/Ascend_910B/wan21_fusionx_vace_q6_k/run.sh \
    --image /workspace/tianyi/models/wan21_fusionx_vace_q6_k/bear.jpg \
    --prompt 'a bear catching a fish' --seed 42 --output /outputs/bear.mp4
```

The [VBench I2V](../../../../evaluation/vbench_i2v/) proxy uses 15 reference pairs and scores 49 frames per clip at 832 × 480 and 16 fps.

```bash
python -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_fusionx_vace_q6_k
```
