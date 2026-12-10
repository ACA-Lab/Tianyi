# Remade Jungle

The workflow loads `jungle_50_epochs.safetensors` at strength 1 on the Wan2.1 I2V 14B scaled FP8 checkpoint, with UMT5, CLIP vision and the Wan2.1 VAE. It uses 30 Euler steps, the simple schedule, CFG 6 and shift 5. [Adapter](https://huggingface.co/Remade-AI/Jungle/tree/2f46f5e10ae0a944dd866dcf3d691c937ae27bfb) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_jungle/run.sh --image /workspace/tianyi/models/remade_jungle/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_jungle/sample.mp4
```

Run `M001709-vbench-i2v15-20261201` used one A100 to generate 17 frames at 512 × 512 and 8 fps. All 15 frozen image/prompt pairs retained the original text, with seeds 42–56. The prompts omitted the adapter’s `1ung13 jungle transformation` activation phrase. This 15-video proxy measures general image-to-video performance under those prompts. All 15 videos decoded. The ten-dimension VBench-I2V mean was **0.778253700886472**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_jungle
```
