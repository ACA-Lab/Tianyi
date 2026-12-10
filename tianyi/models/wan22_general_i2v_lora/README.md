# Wan 2.2 General I2V LoRA

Example input · [bear.jpg](bear.jpg)

```sh
tianyi/models/wan22_general_i2v_lora/run.sh --image /workspace/tianyi/models/wan22_general_i2v_lora/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate --model wan22_general_i2v_lora --expected-frames 17
```

The archived A100 run merged the two author LoRAs into the corresponding Wan 2.2 experts at strength 1.0. LightX2V used 40 steps, guidance 5 for each expert, shift 5, boundary 0.9 and block offload. With the frozen square references, the sampler produced 17 frames at 624 × 624 and 16 fps from the 480 × 832 resolution setting. [Base weights](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3) · [Adapters](https://huggingface.co/lopi999/Wan2.2-I2V_General-NSFW-LoRA/tree/aeef17d7fa51d753ab7d1004ddb4f218a95d756d)

Run `M001197-wan22-vbench15-20261201` scored **0.7917232870605432** across ten VBench I2V dimensions on the 15 frozen prompts and reference images. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
