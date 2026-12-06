# ControlNet 1.1 Anime Lineart on MLU590

This Stable Diffusion ControlNet conditions generation on line drawings from the anime lineart annotator.

~~~sh
tianyi/platforms/MLU_590/controlnet_sd15_lineart_anime_toonout25/run.sh \
  --image /outputs/reference.jpg --prompt "a photograph of the scene" --seed 42 \
  --output /outputs/sample.png
python3 evaluation/toonout_lineart/evaluate_MLU590.py --model controlnet_sd15_lineart_anime_toonout25
~~~

The evaluation measures anime lineart conditioning on the fixed ToonOut subset.

Place the RGB reference at `outputs/reference.jpg`.
