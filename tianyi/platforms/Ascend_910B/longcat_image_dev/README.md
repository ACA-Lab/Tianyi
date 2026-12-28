# LongCat-Image-Dev on Ascend 910B

The runner downloads [LongCat-Image-Dev](https://huggingface.co/meituan-longcat/LongCat-Image-Dev) and uses the prompt as written. All components stay on one 910B in BF16.

```bash
bash tianyi/platforms/Ascend_910B/longcat_image_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

Generate and score the first 100 [GenEval prompts](../../../../evaluation/geneval/).

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model longcat_image_dev
```
