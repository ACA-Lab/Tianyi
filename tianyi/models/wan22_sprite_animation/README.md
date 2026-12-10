# Wan2.2 Attack Sprite Animation

Example input · [avatar-sprite.png](avatar-sprite.png)

```sh
tianyi/models/wan22_sprite_animation/run.sh --image /workspace/tianyi/models/wan22_sprite_animation/avatar-sprite.png \
  --prompt 'A sprite performs a looping animation.' --output /outputs/sprite.mp4
```

The archived A100 workflow applies the matching Sprite Animation and LightX2V adapters to the high- and low-noise Wan2.2 FP8 checkpoints. It generates 25 frames at 640 × 640 and 16 fps with four Euler steps and guidance 1. [Adapter](https://huggingface.co/Teluv/Wan_Video_Attack_Sprite_Animation)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_sprite_animation
```

The archived 15-input VBench I2V proxy score was **0.8414263928475817**. The evaluation uses the original image and prompt pairs and leaves the prompts unchanged. [Evaluation](../../../evaluation/vbench_i2v/README.md)
