# FLUX.2 Multi-Angles LoRA v2 on MLU590

This FLUX.2 LoRA changes the camera viewpoint of a reference image.

~~~sh
tianyi/platforms/MLU_590/flux2_multi_angles_v2/run.sh \
  --image /outputs/input.jpg --prompt "Move the camera to the left" \
  --seed 42 --output /outputs/edit.png
python3 evaluation/imgedit/evaluate_MLU590.py --model flux2_multi_angles_v2
~~~

ImgEdit evaluates 50 edits and saves the Judge results under `outputs/<model>/imgedit50-mlu590/`.

Place the input at `outputs/input.jpg`.
