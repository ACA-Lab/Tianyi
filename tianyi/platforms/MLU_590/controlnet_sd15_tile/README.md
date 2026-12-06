# ControlNet 1.1 Tile on MLU590

Tile ControlNet restores image detail using the reference as a tile condition.

~~~sh
tianyi/platforms/MLU_590/controlnet_sd15_tile/run.sh \
  --image /outputs/input.jpg --prompt "Restore fine detail" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model controlnet_sd15_tile
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`.
