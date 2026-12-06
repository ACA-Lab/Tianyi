# MyneFactory Base on MLU590

MyneFactory Base is a Stable Diffusion checkpoint for text-to-image generation.

~~~sh
tianyi/platforms/MLU_590/mf_base/run.sh \
  --prompt "A red umbrella on a quiet street" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model mf_base
~~~

GenEval scores 100 prompts and writes the results under `outputs/mf_base/geneval100-mlu590/`.
