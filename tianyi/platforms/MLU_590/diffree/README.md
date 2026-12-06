# Diffree on MLU590

Diffree adds objects to images from text instructions.

~~~sh
tianyi/platforms/MLU_590/diffree/run.sh \
  --image /outputs/input.jpg --prompt "Add a stop sign" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model diffree
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`.
