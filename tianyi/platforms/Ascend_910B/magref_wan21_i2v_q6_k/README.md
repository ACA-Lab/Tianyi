# MAGREF Wan2.1 I2V Q6_K on Ascend 910B

The runner downloads the [MAGREF weights](https://huggingface.co/QuantStack/MAGREF_Wan2.1_I2V_14B-GGUF), [LightX2V LoRA](https://huggingface.co/Kijai/WanVideo_comfy) and [Wan encoders and VAE](https://huggingface.co/Comfy-Org/Wan-2.1). Each clip has 17 frames at 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/magref_wan21_i2v_q6_k/run.sh --image /workspace/tianyi/models/magref_wan21_i2v_q6_k/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
```

Evaluate the 15 [VBench I2V samples](../../../../evaluation/vbench_i2v/).

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model magref_wan21_i2v_q6_k
```
