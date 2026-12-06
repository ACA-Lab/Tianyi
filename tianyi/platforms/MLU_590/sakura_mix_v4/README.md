# SakuraMix v4 on MLU590

SakuraMix v4 generates anime-style images with Stable Diffusion 1.5. This MLU recipe loads the checkpoint's bundled VAE in FP16 and uses PNDM.

~~~sh
tianyi/platforms/MLU_590/sakura_mix_v4/run.sh \
  --prompt "A painted scene of cherry blossoms" --seed 42 --output /outputs/sakura.png
python3 evaluation/geneval/evaluate_MLU590.py --model sakura_mix_v4
~~~

GenEval scores 100 prompts and writes the results under `outputs/sakura_mix_v4/geneval100-mlu590/`.
