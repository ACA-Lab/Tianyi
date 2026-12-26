# LivePortrait on MetaX C500

LivePortrait animates a portrait from a driving video or motion template.
The C500 runs the animation with FP16 autocast and uses CPU ONNX Runtime
for face detection and landmarks. The first run downloads the same
[published weights][weights] as A100.

Build the [shared C500 image][image] and set `MUXI_RENDER_DEVICE`.

Example inputs · [portrait.jpg](../../../models/liveportrait/portrait.jpg) · [portrait-motion.mp4](../../../models/liveportrait/portrait-motion.mp4)

~~~sh
tianyi/platforms/MUXI_C500/liveportrait/run.sh \
  --source /workspace/tianyi/models/liveportrait/portrait.jpg \
  --driving /workspace/tianyi/models/liveportrait/portrait-motion.mp4 --seed 42 \
  --output-dir /outputs/liveportrait
~~~

The [evaluation][evaluation] downloads an author example, generates
148 frames and averages grayscale SSIM on 15 evenly spaced face crops.

~~~sh
python3 -m evaluation.liveportrait.evaluate_MUXIC500
~~~

[weights]: https://huggingface.co/KlingTeam/LivePortrait/tree/82a4fa6735ca58432b6ce39301b4b9ee066dea47
[image]: ../../../../dockerfiles/Dockerfile_MUXIC500
[evaluation]: ../../../../evaluation/liveportrait/README.md
