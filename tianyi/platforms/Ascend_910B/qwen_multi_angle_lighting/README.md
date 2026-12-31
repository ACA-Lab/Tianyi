# Qwen Edit 2509 Multi-Angle Lighting on Ascend 910B

Save the source and reference as `outputs/input.jpg` and `outputs/reference.jpg`. [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the [LoRA](https://huggingface.co/dx8152/Qwen-Edit-2509-Multi-Angle-Lighting) download on first use.

```bash
bash tianyi/platforms/Ascend_910B/qwen_multi_angle_lighting/run.sh --image /outputs/input.jpg /outputs/reference.jpg --prompt 'Relight Figure 1 using the luminance map from Figure 2.' --output /outputs/edit.png
```

On the 50 [MIT Multi-Illumination](../../../../evaluation/mid_relighting/) pairs, the normalized Judge score was **0.758** on 910B and **0.754** on A100.

```bash
python3 -m evaluation.mid_relighting.evaluate_ascend910b --model qwen_multi_angle_lighting
```
