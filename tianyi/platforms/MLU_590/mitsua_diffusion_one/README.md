# Mitsua Diffusion One on MLU590

Mitsua Diffusion One is a Stable Diffusion model for text-to-image generation. This recipe uses the bundled VAE in FP16 and the archived PNDM schedule.

~~~sh
tianyi/platforms/MLU_590/mitsua_diffusion_one/run.sh \
  --prompt "A blue ceramic mug" --seed 42 --output /outputs/mug.png
python3 evaluation/geneval/evaluate_MLU590.py --model mitsua_diffusion_one
~~~

The GenEval run scores 100 prompts and saves the results under `outputs/mitsua_diffusion_one/geneval100-mlu590/`.
