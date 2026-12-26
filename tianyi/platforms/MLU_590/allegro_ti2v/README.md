# Allegro TI2V on MLU590

[Allegro TI2V](https://huggingface.co/rhymes-ai/Allegro-TI2V) turns an image and a prompt into a video. The [author’s pipeline](https://github.com/rhymes-ai/Allegro/tree/f395a54b015f7e3296c52f59a45b78acf9dd07f6) crops and resizes the image to 1280 × 720 and uses it as the first frame. With 100 steps and guidance 8, it produces 88 frames at 15 fps.

## Inference

The first run downloads the [same weights as A100](../../../models/allegro_ti2v/config.json) from Hugging Face. Layers run on the MLU, with inactive weights kept in host memory.

Example input · [bear.jpg](../../../models/allegro_ti2v/bear.jpg)

```bash
bash tianyi/platforms/MLU_590/allegro_ti2v/run.sh \
  --image /workspace/tianyi/models/allegro_ti2v/bear.jpg \
  --prompt 'a brown bear in the water' \
  --seed 42 --output /outputs/allegro_ti2v/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs. The mean across ten dimensions was **0.752612** on MLU590 and **0.737369** on A100.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model allegro_ti2v
```
