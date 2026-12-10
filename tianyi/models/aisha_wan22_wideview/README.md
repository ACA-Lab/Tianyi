# Aisha Wan 2.2 Wideview

Example input · [bear.jpg](bear.jpg)

```sh
tianyi/models/aisha_wan22_wideview/run.sh --image /workspace/tianyi/models/aisha_wan22_wideview/bear.jpg --prompt "a brown bear in the water with a fish in its mouth" --output /outputs/bear.mp4
python3 -m evaluation.vbench_i2v.evaluate --model aisha_wan22_wideview --expected-frames 17
```

The A100 run loaded the indexed high-noise adapter and shared DR34ML4Y low-noise adapter at strength 1.0. It used BF16 sampling, model CPU offload, 20 UniPC steps, flow shift 4 and guidance 5. The workflow generates 17 frames at 288 × 448 and 8 fps. [High-noise adapter](https://huggingface.co/Aisha-AI-Official/wan2.2-bbc-handjob-wideview/tree/a7cd6a5fabe86a3d7adbea137647c49866cea7de) · [Low-noise adapter](https://huggingface.co/Aisha-AI-Official/backups/blob/61c811028bbe170f888b89031286905db2116716/DR34ML4Y_I2V_14B_LOW_V2.safetensors)

Run `M000058-i2v-06` scored **0.7883487674328038** over ten VBench I2V dimensions on 15 general reference images and prompts. [VBench I2V protocol](../../../evaluation/vbench_i2v/README.md)
