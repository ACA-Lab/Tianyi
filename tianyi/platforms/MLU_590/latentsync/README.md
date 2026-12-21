# LatentSync on MLU590

LatentSync synchronizes mouth movements in a video with a speech track. This
entry uses the author's 256-pixel fixed-mask model with 20 denoising steps
and guidance 1.5. Model weights and the VAE download from Hugging Face.
[Author source](https://github.com/bytedance/LatentSync/tree/5289c629cd23b4b3dffaebf805e0e012ea90ed23) · [Weights](https://huggingface.co/ByteDance/LatentSync/tree/405eda8eab9f65c1a6e0c292a5dee5a08089e2ae)

## Inference

Save a face video as `outputs/source.mp4` and speech as `outputs/speech.wav`. The command writes the synchronized video to `outputs/synced.mp4`.

```bash
tianyi/platforms/MLU_590/latentsync/run.sh \
    --video /outputs/source.mp4 --audio /outputs/speech.wav \
    --seed 42 --output /outputs/synced.mp4
```

## Evaluation

The evaluator prepares 100 held-out [CREMA-D clips](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc) at 25 fps with FFmpeg 4.4. SyncNet measures lip-sync confidence (LSE-C), distance (LSE-D) and audiovisual offset.

```bash
python3 evaluation/cremad_syncnet/evaluate_MLU590.py --model latentsync
```

Mean LSE-C was 6.6399 on MLU590 and 6.5992 on A100. Higher is better.
