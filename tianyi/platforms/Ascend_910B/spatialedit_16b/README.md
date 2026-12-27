# SpatialEdit-16B on Ascend 910B

The runner downloads [SpatialEdit and its camera LoRA](https://huggingface.co/EasonXiao-888/SpatialEdit-16B), [Qwen3-VL](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) and the [Wan VAE](https://huggingface.co/Wan-AI/Wan2.1-T2V-1.3B).

```bash
bash tianyi/platforms/Ascend_910B/spatialedit_16b/run.sh --image /workspace/tianyi/models/spatialedit_16b/mug.png \
    --prompt 'Rotate the object to show its front left side.' --output /outputs/edit.png
python3 -m evaluation.imgedit.evaluate_ascend910b --model spatialedit_16b
```
