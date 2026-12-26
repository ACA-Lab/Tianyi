# Wan2.2 Attack Sprite Animation on MetaX C500

[Attack Sprite Animation](https://huggingface.co/Teluv/Wan_Video_Attack_Sprite_Animation)
animates a character from a still image and a description of its movement.
The [Wan2.2 workflow](../../../models/wan22_sprite_animation/workflow.json)
uses the high- and low-noise FP8 checkpoints with the matching Attack Sprite
and LightX2V adapters. It produces 25 frames at 640 × 640 and 16 fps.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated render node. On first use, the launcher downloads the
[model files](../../../models/wan22_sprite_animation/config.json) from Hugging Face.

Example input · [avatar-sprite.png](../../../models/wan22_sprite_animation/avatar-sprite.png)

```sh
bash tianyi/platforms/MUXI_C500/wan22_sprite_animation/run.sh \
  --image /workspace/tianyi/models/wan22_sprite_animation/avatar-sprite.png \
  --prompt 'A sprite performs a looping animation.' \
  --seed 42 --output /outputs/sprite.mp4
```

## Evaluation

The [VBench I2V evaluator](../../../../evaluation/vbench_i2v/README.md)
runs the same 15 image and prompt pairs as A100 with seeds 42–56.
Each noise stage uses two Euler steps, guidance 1 and shift 5. The Attack
Sprite and LightX2V adapter strengths are 0.8 and 1.0, respectively.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_sprite_animation
```
