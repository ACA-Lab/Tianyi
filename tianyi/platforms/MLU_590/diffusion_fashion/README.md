# Diffusion Fashion on MLU590

Diffusion Fashion is a Stable Diffusion checkpoint for generating fashion images from text.

~~~sh
tianyi/platforms/MLU_590/diffusion_fashion/run.sh \
  --prompt "A black jacket on a mannequin" --seed 42 --output /outputs/jacket.png
python3 evaluation/geneval/evaluate_MLU590.py --model diffusion_fashion
~~~

The GenEval run scores 100 prompts and saves the results under `outputs/diffusion_fashion/geneval100-mlu590/`.
