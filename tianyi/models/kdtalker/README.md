# KDTalker

KDTalker animates a portrait with driving speech on one A100. The launcher uses the shared CUDA 12.4 image and downloads the pinned checkpoints. It renders at 25 fps and attaches the trimmed audio track to the MP4. [Model weights](https://huggingface.co/ChaolongYang/KDTalker)

The [VBench evaluation](../../../evaluation/kdtalker_vbench/README.md) uses the synthetic id0888 portrait and eight seconds of LibriSpeech audio on all three devices.

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```bash
GPU_ID=0 tianyi/models/kdtalker/run.sh \
  --portrait /workspace/tianyi/models/kdtalker/portrait.jpg --audio /workspace/tianyi/models/kdtalker/sample-speech.wav \
  --output /outputs/kdtalker.mp4
```

The upstream KDTalker code is available for research under CC BY-NC 4.0. Tianyi adapts checkpoint loading, argument handling and the FFmpeg mux call. [Upstream license notice](https://github.com/chaolongy/KDTalker/blob/f78bf4c9c48d5ee639f45249be86977f7ef5a8dd/README.md)
