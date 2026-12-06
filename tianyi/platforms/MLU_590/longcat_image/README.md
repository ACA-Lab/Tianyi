# LongCat-Image on MLU590

LongCat-Image generates images from text prompts.

~~~sh
tianyi/platforms/MLU_590/longcat_image/run.sh \
  --prompt "a photograph of a red bicycle" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model longcat_image
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
