# Netflix VOID

Remove objects and their interactions from a video using the native VOID pass-1 checkpoint. A sample directory contains `input_video.mp4`, its four-class `quadmask_0.mp4`, and `prompt.json` with a `bg` field describing the desired scene. The CUDA 12.4 image supplies the author pipeline. The launcher downloads the VOID checkpoint and CogVideoX-Fun base from Hugging Face. [Author code](https://github.com/netflix/void-model/tree/e3914f8f551dd4b880661991fd6b28cd1699a97a) · [Weights](https://huggingface.co/netflix/void-model/tree/1a0ed95d55ff6a85b7501ce82cde21d3be695943)

Example input · [lime](lime/)

```bash
GPU_ID=0 tianyi/models/void_video_edit/run.sh \
  --input-dir /workspace/tianyi/models/void_video_edit/lime --output-dir /outputs/void/result
```

The A100 workflow uses BF16, model CPU offload, 30 denoising steps, and the author's 85-frame window at 12 fps. Add `--save-tensor` to retain the pre-encode output used by the [lime evaluation](../../../evaluation/void_lime/).
