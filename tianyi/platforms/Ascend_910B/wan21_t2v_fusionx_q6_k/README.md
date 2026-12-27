# Wan2.1 T2V FusionX Q6_K on Ascend 910B

The runner downloads [FusionX](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX-GGUF) and the [text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1). The [eight-step workflow](../../../models/wan21_t2v_fusionx_q6_k/workflow.json) generates 81 frames at 1024 × 576 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan21_t2v_fusionx_q6_k/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
python3 -m evaluation.vbench_t2v.evaluate_ascend910b --model wan21_t2v_fusionx_q6_k
```
