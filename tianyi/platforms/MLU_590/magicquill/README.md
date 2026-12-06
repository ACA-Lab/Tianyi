# MagicQuill on MLU590

MagicQuill uses BrushNet and ControlNet to edit a masked region of a Stable Diffusion image.

~~~sh
tianyi/platforms/MLU_590/magicquill/run.sh \
  --image /outputs/input.jpg --mask /outputs/mask.png --prompt "Add a red umbrella" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model magicquill
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`. Place the edit mask at `outputs/mask.png`.
