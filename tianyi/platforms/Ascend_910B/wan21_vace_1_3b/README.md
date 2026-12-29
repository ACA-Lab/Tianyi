# Wan2.1 VACE 1.3B on Ascend 910B

[Wan2.1 VACE](https://huggingface.co/Wan-AI/Wan2.1-VACE-1.3B-diffusers) fills 79 frames between your image and the last frame of the [UniAnimate-DiT video](https://github.com/ali-vilab/UniAnimate-DiT/blob/61d882c25385042f0cf5bcdaf6853238d9756d68/data/videos/source_video.mp4).

```sh
bash tianyi/platforms/Ascend_910B/wan21_vace_1_3b/run.sh \
  --image /workspace/tianyi/models/wan21_vace_1_3b/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan21_vace_1_3b
```

The 15 [VBench I2V](../../../../evaluation/vbench_i2v/) clips run at 480 × 768 and 16 fps. The ten-dimension mean was **0.748207** on 910B and **0.724739** on A100.
