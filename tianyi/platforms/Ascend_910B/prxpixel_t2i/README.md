# PRXPixel T2I on Ascend 910B

The first run downloads [Photoroom PRXPixel](https://huggingface.co/Photoroom/prxpixel-t2i). It generates a 1024 × 1024 image in 28 steps with guidance 5 and CPU offloading.

```bash
bash tianyi/platforms/Ascend_910B/prxpixel_t2i/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Evaluate the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model prxpixel_t2i
```
