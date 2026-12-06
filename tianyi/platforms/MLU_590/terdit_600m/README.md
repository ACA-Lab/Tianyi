# TerDiT 600M on MLU590

TerDiT 600M generates images conditioned on ImageNet class indices.

~~~sh
tianyi/platforms/MLU_590/terdit_600m/run.sh \
  --class-labels 207 --seed 42 --output-dir /outputs/terdit
python3 evaluation/imagenet100/evaluate_MLU590.py --model terdit_600m
~~~

The evaluation scores generated images on the fixed ImageNet-100 protocol.
