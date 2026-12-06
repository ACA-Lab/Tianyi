# PixNerd XL/16 on MLU590

PixNerd XL/16 generates images conditioned on an ImageNet class index.

~~~sh
tianyi/platforms/MLU_590/pixnerd_xl_p16/run.sh \
  --label 207 --output-dir /outputs/pixnerd
python3 evaluation/imagenet100/evaluate_MLU590.py --model pixnerd_xl_p16
~~~

The evaluation scores generated images on the fixed ImageNet-100 protocol.
