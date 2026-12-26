# HunyuanPortrait on MLU590

HunyuanPortrait transfers the pose and expression from a driving video to
a source portrait. The FP16 preset generates a 512 × 512 crop in 25 steps,
then pastes it back into the source image. The launcher downloads the pinned
checkpoints and writes `cropped.mp4` and `full_resolution.mp4`.
[Source](https://github.com/Tencent-Hunyuan/HunyuanPortrait/tree/48bae74f79b1ab84e84e95a0ca99d0b176781a80) · [Weights](https://huggingface.co/tencent/HunyuanPortrait/tree/019a5cbfb5d6f512965e0bd43d222b30afb323e1)

Example inputs · [portrait.jpg](../../../models/hunyuan_portrait/portrait.jpg) · [portrait-motion.mp4](../../../models/hunyuan_portrait/portrait-motion.mp4)

```sh
bash tianyi/platforms/MLU_590/hunyuan_portrait/run.sh \
  --image /workspace/tianyi/models/hunyuan_portrait/portrait.jpg \
  --driver /workspace/tianyi/models/hunyuan_portrait/portrait-motion.mp4 \
  --output /outputs/portrait_animation
```

The identity benchmark uses the author's driving clip and 15 source
portraits. It scores the cropped clips with ArcFace on the CPU, using the
same frame selection as A100.

```sh
python3 evaluation/hunyuan_portrait_identity/evaluate_MLU590.py --model hunyuan_portrait
```
