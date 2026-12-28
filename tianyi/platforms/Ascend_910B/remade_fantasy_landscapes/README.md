# Remade Fantasy Landscapes on Ascend 910B

The [Fantasy Landscapes LoRA](https://huggingface.co/Remade-AI/Fantasy-Landscapes) runs on
[Wan2.1 I2V](https://huggingface.co/Comfy-Org/Wan-2.1) with the
[Wan text and image encoders](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P).
Each clip has nine 384 × 384 frames at 8 fps.

```sh
tianyi/platforms/Ascend_910B/remade_fantasy_landscapes/run.sh \
  --image /workspace/tianyi/models/remade_fantasy_landscapes/landscape.jpg \
  --prompt "A castle rises from the clouds as the camera moves forward." --output /outputs/fantasy.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model remade_fantasy_landscapes
```

On 15 [VBench I2V](../../../../evaluation/vbench_i2v/) image and prompt pairs, the ten-dimension mean was **0.766283** (A100 **0.745646**).
