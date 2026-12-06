# Furry Diffusion on MLU590

Furry Diffusion is a Stable Diffusion checkpoint for drawing anthropomorphic animals.

~~~sh
tianyi/platforms/MLU_590/furry_diffusion/run.sh \
  --prompt "an illustration of a fox wearing a scarf" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model furry_diffusion
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
