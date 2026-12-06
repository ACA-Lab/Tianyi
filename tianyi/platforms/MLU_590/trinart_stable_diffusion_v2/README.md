# Trinart Stable Diffusion v2 on MLU590

Trinart v2 is a Stable Diffusion checkpoint for anime and illustration generation.

~~~sh
tianyi/platforms/MLU_590/trinart_stable_diffusion_v2/run.sh \
  --prompt "An illustration of a bicycle by the sea" --seed 42 --output /outputs/sample.png
python3 evaluation/geneval/evaluate_MLU590.py --model trinart_stable_diffusion_v2
~~~

GenEval scores 100 prompts and writes the results under `outputs/trinart_stable_diffusion_v2/geneval100-mlu590/`.
