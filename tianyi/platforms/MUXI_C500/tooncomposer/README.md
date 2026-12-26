# ToonComposer on MetaX C500

[ToonComposer](https://github.com/TencentARC/ToonComposer) takes a colored
first frame, a prompt and one or more timed sketches. It colors the sketches
and generates the frames between them.

## Inference

Follow the [C500 setup](../README.md#setup) and select one card. The runner
downloads the [480p checkpoint](https://huggingface.co/TencentARC/ToonComposer)
and [Wan2.1 I2V base](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-480P)
from Hugging Face.

Frame indices start at zero.
This example puts the sketch halfway through a 33-frame clip.

Example inputs · [avatar.png](../../../models/tooncomposer/avatar.png) · [avatar-line-end.png](../../../models/tooncomposer/avatar-line-end.png)

```bash
bash tianyi/platforms/MUXI_C500/tooncomposer/run.sh \
  --image /workspace/tianyi/models/tooncomposer/avatar.png \
  --sketch 16 /workspace/tianyi/models/tooncomposer/avatar-line-end.png \
  --prompt 'A cartoon character waves.' \
  --seed 42 --output-dir /outputs/lantern
```

The runner saves `generated.mp4` and the conditioned frames as PNGs in
`outputs/lantern/`. It uses 15 steps, guidance 5 and sketch strength 0.5.

## Evaluation

The [showcase evaluation](../../../../evaluation/tooncomposer_showcase/README.md#metax-c500)
uses three scenes and six sketch keyframes from the authors.

```bash
python3 evaluation/tooncomposer_showcase/evaluate_MUXIC500.py
```
