# ToonComposer on MLU590

[ToonComposer](https://github.com/TencentARC/ToonComposer) animates a color image using sketches at selected keyframes. The launcher downloads the 480p ToonComposer checkpoint and Wan2.1 I2V 14B weights from Hugging Face.

## Inference

Sketch indices start at zero. This example places a sketch halfway through a 33-frame clip.

Example inputs · [avatar.png](../../../models/tooncomposer/avatar.png) · [avatar-line-end.png](../../../models/tooncomposer/avatar-line-end.png)

~~~sh
tianyi/platforms/MLU_590/tooncomposer/run.sh \
  --image /workspace/tianyi/models/tooncomposer/avatar.png \
  --sketch 16 /workspace/tianyi/models/tooncomposer/avatar-line-end.png \
  --prompt 'A cartoon character waves.' \
  --output-dir /outputs/tooncomposer
~~~

The model runs 15 sampling steps on one MLU590. The video and lossless keyframes are written to `outputs/tooncomposer/`.

## Showcase evaluation

~~~sh
python3 evaluation/tooncomposer_showcase/evaluate_MLU590.py --model tooncomposer
~~~

The evaluator downloads the three [showcase cases](../../../../evaluation/tooncomposer_showcase/README.md), measures edge F1 at six sketch frames and saves the per-clip scores and mean in `outputs/tooncomposer/metrics.json`.
