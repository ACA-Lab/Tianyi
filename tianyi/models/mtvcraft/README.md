# MTVCraft

Generate a 720 × 480 talking video from supplied speech and a prompt. This entry uses the authors' single-speaker model with silent accompaniment and music tracks. It runs on one A100 and fetches the pinned model and audio encoder from Hugging Face. [Model card](https://huggingface.co/BAAI/MTVCraft)

Example input · [sample-speech.wav](sample-speech.wav)

```bash
GPU_ID=0 tianyi/models/mtvcraft/run.sh \
  --speech /workspace/tianyi/models/mtvcraft/sample-speech.wav --prompt 'A man speaks while facing the camera.' \
  --output /outputs/mtvcraft.mp4
```
