# Remade Gun-Shooting

Example input · [bear.jpg](bear.jpg)

```sh
tianyi/models/remade_gun_shooting/run.sh --image /workspace/tianyi/models/remade_gun_shooting/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' --output /outputs/sample.mp4
```

The A100 workflow uses the scaled FP8 Wan2.1 I2V checkpoint and generates 33 frames at 480 × 320 and 8 fps. It uses 30 Euler steps, guidance 6, shift 5 and LoRA strength 1. [Adapter](https://huggingface.co/Remade-AI/Gun-Shooting/tree/f550e62c10ad9a25dbab34df34094ccc60b98de3) · [Workflow](../remade_wan_i2v.json)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_gun_shooting
```

The archived VBench I2V proxy score is **0.7822093525711042** across ten dimensions on 15 frozen image and prompt pairs. The prompt text stayed unchanged throughout the run. [Evaluation](../../../evaluation/vbench_i2v/README.md)
