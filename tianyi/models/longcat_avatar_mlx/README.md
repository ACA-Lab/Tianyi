# LongCat-Video-Avatar 1.5 DMD Merged

Run the BF16 DMD-merged model on four A100s. The launcher uses the shared CUDA 12.4 image. The first run downloads the pinned MLX checkpoint and caches the converted CUDA layout alongside the source. The conversion renames T5 keys and permutes convolution axes without changing weight values.

Example inputs · [portrait.jpg](portrait.jpg) · [sample-speech.wav](sample-speech.wav)

```bash
GPU_ID=0,1,2,3 bash tianyi/models/longcat_avatar_mlx/run.sh \
  --image /workspace/tianyi/models/longcat_avatar_mlx/portrait.jpg --audio /workspace/tianyi/models/longcat_avatar_mlx/sample-speech.wav \
  --prompt "A person speaks to the camera." --output /outputs/longcat-avatar.mp4
```

[LibriSpeech evaluation](../../../evaluation/longcat_avatar_librispeech/) · [Source checkpoint](https://huggingface.co/mlx-community/LongCat-Video-Avatar-1.5-bf16-dmd-merged) · [Upstream inference](https://github.com/meituan-longcat/LongCat-Video)
