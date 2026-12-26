# HunyuanPortrait on MetaX C500

HunyuanPortrait animates a source portrait with facial expression and head
motion from a driving video. The runner downloads the published weights and
uses the author's 512 × 512 FP16 pipeline, 25 steps, and appearance and motion
guidance 2.0 on one C500. It writes the cropped portrait and the full-resolution
composition to the output directory. [Author code and examples](https://github.com/Tencent-Hunyuan/HunyuanPortrait/tree/48bae74f79b1ab84e84e95a0ca99d0b176781a80) ·
[Model weights](https://huggingface.co/tencent/HunyuanPortrait/tree/019a5cbfb5d6f512965e0bd43d222b30afb323e1)

Example inputs · [portrait.jpg](../../../models/hunyuan_portrait/portrait.jpg) · [portrait-motion.mp4](../../../models/hunyuan_portrait/portrait-motion.mp4)

```sh
bash tianyi/platforms/MUXI_C500/hunyuan_portrait/run.sh \
  --image /workspace/tianyi/models/hunyuan_portrait/portrait.jpg \
  --driver /workspace/tianyi/models/hunyuan_portrait/portrait-motion.mp4 --seed 42 \
  --output /outputs/hunyuan_portrait
```

Run the [identity evaluation](../../../../evaluation/hunyuan_portrait_identity/)
with the same 15 portraits and shared driver as A100. It scores identity
preservation against each source portrait with ArcFace.

```sh
python3 -m evaluation.hunyuan_portrait_identity.evaluate_MUXIC500
```
