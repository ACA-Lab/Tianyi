# Wan2.2 Attack Sprite Animation on Ascend 910B

Both [Wan2.2](https://huggingface.co/Comfy-Org/Wan-2.2) stages apply LightX2V and [Attack Sprite](https://huggingface.co/Teluv/Wan_Video_Attack_Sprite_Animation) LoRAs. The [Wan2.1 VAE](https://huggingface.co/Comfy-Org/Wan-2.1) decodes 25 frames at 640 × 640.

```sh
tianyi/platforms/Ascend_910B/wan22_sprite_animation/run.sh \
  --image /workspace/tianyi/models/wan22_sprite_animation/avatar-sprite.png \
  --prompt "A sprite performs a looping animation." --seed 42 --output /outputs/sprite.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_sprite_animation --expected-frames 25
```

Across the 15 [VBench I2V samples](../../../../evaluation/vbench_i2v/), the ten-dimension mean was **0.843567** on 910B and **0.841426** on A100.
