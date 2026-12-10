# Allegro TI2V

Animate a reference image with the original Allegro TI2V pipeline. The preprocessor center-crops and resizes the conditioning frame to 1280 × 720, places it at frame zero and applies the author’s prompt template. One A100 generated 88 frames at 15 FPS with 100 steps and guidance 8. [Model weights](https://huggingface.co/rhymes-ai/Allegro-TI2V/tree/eaac4927c4f42eb20cd21d0c2c4e58a8af34cd62) · [Author pipeline](https://github.com/rhymes-ai/Allegro/tree/f395a54b015f7e3296c52f59a45b78acf9dd07f6)

Example input · [bear.jpg](bear.jpg)

```bash
bash tianyi/models/allegro_ti2v/run.sh --image /workspace/tianyi/models/allegro_ti2v/bear.jpg --prompt 'a brown bear in the water' --seed 42 --output /outputs/allegro_ti2v/bear.mp4
```

All 15 paired fixtures decoded. The mean over ten VBench I2V dimensions was **0.737369**. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```bash
python3 evaluation/vbench_i2v/evaluate.py --model allegro_ti2v
```
