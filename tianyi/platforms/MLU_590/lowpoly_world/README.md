# Lowpoly World on MLU590

Lowpoly World is a Stable Diffusion checkpoint for low-poly illustrations.

~~~sh
tianyi/platforms/MLU_590/lowpoly_world/run.sh \
  --prompt "a low-poly cabin in the mountains" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model lowpoly_world
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
