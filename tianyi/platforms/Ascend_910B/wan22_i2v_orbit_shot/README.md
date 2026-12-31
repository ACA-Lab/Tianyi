# Wan2.2 I2V 14B Orbit Shot LoRA on Ascend 910B

The [Wan2.2 checkpoint](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/596658fd9ca6b7b71d5057529bbf319ecbc61d74) and [Orbit Shot adapters](https://huggingface.co/ostris/wan22_i2v_14b_orbit_shot_lora/tree/7b637fe0079bbf4ac0f977ff2c58971b8835b9c7) download on first use. The [bear image](../../../models/wan22_i2v_orbit_shot/bear.jpg) produces 81 frames at 704 × 560 and 16 fps.

```bash
bash tianyi/platforms/Ascend_910B/wan22_i2v_orbit_shot/run.sh \
    --image /workspace/tianyi/models/wan22_i2v_orbit_shot/bear.jpg \
    --prompt 'a brown bear in the water with a fish in its mouth' \
    --seed 42 --output /outputs/bear.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/) downloads 15 condition images. The mean over 10 dimensions was **0.854046** on 910B and **0.831133** on A100.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model wan22_i2v_orbit_shot
```
