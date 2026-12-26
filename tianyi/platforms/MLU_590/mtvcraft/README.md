# MTVCraft on MLU590

[MTVCraft](https://huggingface.co/BAAI/MTVCraft/tree/ba648ae640757dcf86969af61aa95905d18c4bb7) generates a talking video from speech and a prompt. This example uses the single-speaker checkpoint with silent music and accompaniment. The audio encoder runs in FP32 and the video model runs in BF16 on one MLU590.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and place a mono 16-bit PCM recording at 16 kHz in `outputs/speech.wav`. The launcher downloads the weights from Hugging Face. It uses 20 sampling steps with dynamic guidance at scale 6 and writes a 720 × 480 MP4 at 24 fps.

```bash
bash tianyi/platforms/MLU_590/mtvcraft/run.sh \
  --speech /outputs/speech.wav --prompt 'A man speaks while facing the camera.' \
  --seed 188 --output /outputs/mtvcraft.mp4
```

## Evaluation

The evaluator takes 2.1 seconds of speech from the [author's video](https://huggingface.co/BAAI/MTVCraft/blob/ba648ae640757dcf86969af61aa95905d18c4bb7/video.mp4), starting at 6 seconds. It checks the audio against the A100 input, generates one 51-frame clip and saves the ten VBench scores and their mean in `outputs/mtvcraft/vbench/vbench_metrics.json`.

```bash
python3 evaluation/mtvcraft_vbench/evaluate_MLU590.py --model mtvcraft
```
