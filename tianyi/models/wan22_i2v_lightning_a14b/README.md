# Wan2.2 I2V A14B Lightning

The A100 evaluation used the merged Lightning experts in BF16 and loaded the Wan VAE in FP32. The pipeline resizes each reference internally to the frozen 1280 × 720 canvas. Generation used 40 steps at CFG 4, yielding 81 frames at 1280 × 720 and 16 FPS. [Checkpoint](https://huggingface.co/magespace/Wan2.2-I2V-A14B-Lightning-Diffusers/tree/c50a3127042289c1de9703c9d8df365f24b3a59a) · [Sampling settings](config.json)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/wan22_i2v_lightning_a14b/run.sh --image /workspace/tianyi/models/wan22_i2v_lightning_a14b/bear.jpg --prompt 'a bear in the water' --seed 42 --output /outputs/wan22_i2v_lightning_a14b/bear.mp4
```

All 15 archived clips decoded. Their mean over 10 VBench dimensions was **0.8331243216695577**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model wan22_i2v_lightning_a14b
```
