# LivePortrait

Animate a source portrait using a driving video on one A100. The CUDA 12.4 image contains the upstream LivePortrait code. Inference downloads the pinned motion, rendering and face detection weights from Hugging Face. The landmark and face detection ONNX models run on the CPU, matching the recorded run. [Source](https://github.com/KlingAIResearch/LivePortrait/tree/9b294b3d0536135442ea73cb01e6cb3ca7029dd3) · [Weights](https://huggingface.co/KlingTeam/LivePortrait/tree/82a4fa6735ca58432b6ce39301b4b9ee066dea47)

Example input · [portrait.jpg](portrait.jpg)

```bash
GPU_ID=0 tianyi/models/liveportrait/run.sh \
  --source /workspace/tianyi/models/liveportrait/portrait.jpg --driving /outputs/driving.mp4 \
  --output-dir /outputs/liveportrait
```

The pipeline saves the animated MP4 and a side-by-side preview. Use the [author-example evaluation](../../../evaluation/liveportrait/) to reproduce the archived score.
