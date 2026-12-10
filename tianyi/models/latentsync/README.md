# LatentSync

Synchronize mouth movement in a video to an input audio track. This entry uses
the official 256-pixel fixed-mask pipeline, with 20 denoising steps and
guidance 1.5 on one A100. Model weights and the VAE download from Hugging Face.
[Author source](https://github.com/bytedance/LatentSync/tree/5289c629cd23b4b3dffaebf805e0e012ea90ed23) · [Weights](https://huggingface.co/ByteDance/LatentSync/tree/405eda8eab9f65c1a6e0c292a5dee5a08089e2ae)

Example inputs · [portrait-motion.mp4](portrait-motion.mp4) · [sample-speech.wav](sample-speech.wav)

```bash
bash tianyi/models/latentsync/run.sh \
    --video /workspace/tianyi/models/latentsync/portrait-motion.mp4 --audio /workspace/tianyi/models/latentsync/sample-speech.wav \
    --seed 42 --output /outputs/synced.mp4
```

Place the video and audio in the repository's `outputs/` directory.

```bash
python3 -m evaluation.cremad_syncnet.evaluate
```

The evaluation uses 100 paired videos and WAV files drawn from the
speaker-disjoint CREMA-D test split. The frozen subset spans 19 held-out
actors and retains clips with at least 64 video frames and 2.60 seconds of
paired audio. FFmpeg 4.4 prepares the 25 fps input videos with x264.
Seeds follow fixture order, starting at 42. The official
LatentSync evaluator reports per-clip LSE-C, LSE-D and AV offset. The
archived macro LSE-C was **6.5883392620**, with 100 scored clips.
[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc)
