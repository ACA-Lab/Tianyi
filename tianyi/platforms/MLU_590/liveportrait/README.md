# LivePortrait on MLU590

LivePortrait transfers expression and head motion from a driving video to a source portrait. The MLU runner shares the author weights and FP16 autocast with the A100 runner. Face detection and landmark extraction use CPU ONNX Runtime on both platforms. [Upstream LivePortrait](https://github.com/KlingAIResearch/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3) · [Weights](https://huggingface.co/KlingTeam/LivePortrait/tree/82a4fa6735ca58432b6ce39301b4b9ee066dea47)

Example inputs · [portrait.jpg](../../../models/liveportrait/portrait.jpg) · [portrait-motion.mp4](../../../models/liveportrait/portrait-motion.mp4)

```sh
bash tianyi/platforms/MLU_590/liveportrait/run.sh \
  --source /workspace/tianyi/models/liveportrait/portrait.jpg \
  --driving /workspace/tianyi/models/liveportrait/portrait-motion.mp4 \
  --output-dir /outputs/liveportrait
```

The evaluation downloads the authors' portrait and 148-frame motion template, then scores 15 frames on a fixed face crop. The score measures appearance preservation against the source portrait. [LivePortrait evaluation](../../../../evaluation/liveportrait/README.md)

```sh
python3 evaluation/liveportrait/evaluate_MLU590.py --model liveportrait
```
