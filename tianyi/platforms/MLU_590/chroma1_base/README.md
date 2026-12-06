# Chroma1 Base on MLU590

Chroma1 Base is a text-to-image diffusion model.

~~~sh
tianyi/platforms/MLU_590/chroma1_base/run.sh \
  --prompt "a wooden bench under an oak tree" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model chroma1_base
~~~

GenEval scores 100 prompts and writes `geneval_metrics.json` under `outputs/<model>/geneval100-mlu590/`.
