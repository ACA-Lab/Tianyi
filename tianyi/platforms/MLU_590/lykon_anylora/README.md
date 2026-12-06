# AnyLoRA on MLU590

AnyLoRA is a Stable Diffusion 1.5 checkpoint also used as a base for LoRA training.

~~~sh
tianyi/platforms/MLU_590/lykon_anylora/run.sh \
  --prompt "a cat sleeping on a windowsill" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model lykon_anylora
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
