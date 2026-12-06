# LongCat-Image-Edit on MLU590

LongCat-Image-Edit edits a reference image from a text instruction.

~~~sh
tianyi/platforms/MLU_590/longcat_image_edit/run.sh \
  --image /outputs/input.jpg --prompt "Make the sky cloudy" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model longcat_image_edit
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`.
