# Wan 2.2 I2Pee V4

Example input · [bear.jpg](bear.jpg)

```sh
tianyi/models/wan22_i2pee_v4/run.sh --image /workspace/tianyi/models/wan22_i2pee_v4/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate --model wan22_i2pee_v4 --expected-frames 81
```

The archived A100 workflow applied a separate V4 LoRA at strength 1.0 to each FP16 Wan 2.2 I2V expert. It used 40 UniPC steps, switching experts at step 20, and generated 81 frames at 480 × 832 and 16 fps. [Base weights](https://huggingface.co/Wan-AI/Wan2.2-I2V-A14B/tree/206a9ee1b7bfaaf8f7e4d81335650533490646a3) · [Adapters](https://huggingface.co/obsxrver/wan2.2-i2v-blink-piss/tree/61bee84142c12a430fb90e8ea94aa90b172901fb)

Run `M001437-i2v-07` scored **0.8801371958414623** over ten VBench I2V dimensions on 15 frozen reference images and prompts. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
