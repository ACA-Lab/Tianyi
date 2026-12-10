# Remade Kissing

The workflow loads `kissing_30_epochs.safetensors` at strength 1 on the Wan2.1 I2V 14B scaled FP8 checkpoint, with UMT5, CLIP vision and the Wan2.1 VAE. It uses 30 Euler steps, the simple schedule, CFG 6 and shift 5. [Adapter](https://huggingface.co/Remade-AI/kissing/tree/32dafdc694b3534b5ff36edb1fb70e95ede3cec6) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/remade_kissing/run.sh --image /workspace/tianyi/models/remade_kissing/bear.jpg --prompt 'a brown bear in the water with a fish in its mouth' --seed 42 --output /outputs/remade_kissing/sample.mp4
```

Run `M001710-kissing-i2v15-20261125` used one A100 to generate 49 frames at 832 × 480 and 16 fps. All 15 frozen image/prompt pairs retained the original text, with seeds 42–56. The prompts omitted the adapter’s `k144ing kissing` activation phrase. This 15-video proxy measures general image-to-video performance under those prompts. All 15 videos decoded. The ten-dimension VBench-I2V mean was **0.82119019633456**. [Evaluation](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model remade_kissing
```
