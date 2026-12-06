# Qwen Edit 2511 Anything2Real on MLU590

Anything2Real is a Qwen Image Edit adapter for rendering illustrations as realistic images.

~~~sh
tianyi/platforms/MLU_590/qwen_edit_anything2real/run.sh \
  --image /outputs/input.jpg --prompt "Make it look like a real photograph" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_anything2real
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`.
