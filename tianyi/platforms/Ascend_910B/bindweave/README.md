# BindWeave 14B on Ascend 910B

The first run downloads [BindWeave](https://huggingface.co/Kijai/WanVideo_comfy/tree/main/Bindweave), [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) and the [Wan 2.1 encoders and VAE](https://modelscope.cn/models/Comfy-Org/Wan_2.1_ComfyUI_repackaged).

```bash
bash tianyi/platforms/Ascend_910B/bindweave/run.sh \
    --image /workspace/tianyi/models/bindweave/kitchen-00.jpg \
    --prompt 'A yellow toy bulldozer rolls forward' --output /outputs/video.mp4
```

Evaluate the 15 [VBench I2V pairs](../../../../evaluation/vbench_i2v/).

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model bindweave
```
