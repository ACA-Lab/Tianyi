# Wan2.2 I2V 14B Orbit Shot LoRA

Animate a reference image with the two Orbit Shot adapters. Each adapter is applied at strength 1 to its corresponding high- or low-noise Wan2.2 expert. One A100 runs the BF16 pipeline with model CPU offload, 40 UniPC steps and guidance 3.5. The reference aspect ratio determines the 16-pixel grid size within a target area of 480 × 832. [Orbit Shot adapters](https://huggingface.co/ostris/wan22_i2v_14b_orbit_shot_lora/tree/7b637fe0079bbf4ac0f977ff2c58971b8835b9c7) · [Base checkpoint](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/596658fd9ca6b7b71d5057529bbf319ecbc61d74)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan22_i2v_orbit_shot/run.sh --image /workspace/tianyi/models/wan22_i2v_orbit_shot/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/wan22_i2v_orbit_shot/sample.mp4
```

Run `M001490-i2v-13` produced 15 decodable 624 × 624 clips, each with 81 frames at 16 fps. Its ten-dimension VBench I2V macro mean was **0.8311334002467842**. [Frozen prompts, images and scoring](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan22_i2v_orbit_shot
```
