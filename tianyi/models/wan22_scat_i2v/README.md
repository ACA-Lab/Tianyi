# Wan 2.2 Scat I2V

Example input · [bear.jpg](bear.jpg)

```sh
tianyi/models/wan22_scat_i2v/run.sh --image /workspace/tianyi/models/wan22_scat_i2v/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate --model wan22_scat_i2v --expected-frames 9
```

The A100 run applied separate high- and low-noise adapters at strength 1.0, with BF16 sampling and model CPU offload. It resized references to 448 × 256 and generated nine frames at 8 fps using eight UniPC steps, flow shift 4 and guidance 5. [Base checkpoint](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B-Diffusers/tree/596658fd9ca6b7b71d5057529bbf319ecbc61d74) · [Adapters](https://huggingface.co/obsxrver/wan2.2-i2v-scat/tree/bb69bcfa78357408904ed820413bb286fff559f4)

Run `M001438-i2v-07` scored **0.7659395984548787** across ten VBench I2V dimensions on 15 frozen reference images and prompts. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
