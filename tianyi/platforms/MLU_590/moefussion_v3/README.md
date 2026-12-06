# moeFussion v3.0.0 on MLU590

moeFussion v3.0.0 generates anime-style images from text.

~~~sh
tianyi/platforms/MLU_590/moefussion_v3/run.sh \
  --prompt "an anime drawing of a city at dusk" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model moefussion_v3
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
