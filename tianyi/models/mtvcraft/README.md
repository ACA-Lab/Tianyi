# MTVCraft

Generate a 720 × 480 talking video from supplied speech and a prompt. This entry uses the authors' single-speaker model with silent accompaniment and music tracks. It runs on one A100 and fetches the pinned model and audio encoder from Hugging Face. [Model card](https://huggingface.co/BAAI/MTVCraft)

Place a mono, PCM 16-bit WAV at 16 kHz under `outputs/`.

```bash
GPU_ID=0 tianyi/models/mtvcraft/run.sh \
  --speech /outputs/speech.wav --prompt 'A man speaks while facing the camera.' \
  --output /outputs/mtvcraft.mp4
```
