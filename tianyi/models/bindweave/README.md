# BindWeave 14B

This route uses Kijai's FP16 CUDA checkpoint and the Qwen2.5-VL-7B reference features. The archived run used one A100, 20 offloaded blocks and 50 UniPC steps at CFG 5. It saved 81 frames at 832 × 480 and 16 fps. [BindWeave](https://huggingface.co/ByteDance/BindWeave) · [CUDA checkpoint](https://huggingface.co/Kijai/WanVideo_comfy/blob/8260d429d19fd7a72304cad059160b95d843913f/Bindweave/Wan2_1-I2V-14B-Bindweave_fp16.safetensors)

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```bash
bash tianyi/models/bindweave/run.sh --image /workspace/tianyi/models/bindweave/kitchen-00.jpg \
    --prompt 'A yellow toy bulldozer rolls forward' --output /outputs/video.mp4
python3 -m evaluation.vbench_i2v.evaluate --model bindweave
```

The archived 15-pair VBench I2V score was **0.7392695514238852**. [VBench I2V](../../../evaluation/vbench_i2v/README.md)
