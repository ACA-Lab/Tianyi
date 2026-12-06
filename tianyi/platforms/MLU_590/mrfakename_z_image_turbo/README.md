# Z-Image-Turbo (mrfakename) on MLU590

This Z-Image-Turbo checkpoint generates 1024 × 1024 images in nine steps. On MLU, the original rotary frequencies are represented as real and imaginary parts.

~~~sh
tianyi/platforms/MLU_590/mrfakename_z_image_turbo/run.sh \
  --prompt "A bright red bicycle" --seed 42 --output /outputs/bicycle.png
python3 evaluation/geneval/evaluate_MLU590.py --model mrfakename_z_image_turbo
~~~

GenEval scores 100 prompts and writes the results under `outputs/mrfakename_z_image_turbo/geneval100-mlu590/`.
