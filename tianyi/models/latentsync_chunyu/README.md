# LatentSync (chunyu-li)

Synchronize mouth movement with an input audio track using the pinned
chunyu-li release. The shared CUDA 12.4 image uses Python 3.8 and PyTorch 2.4.1
for this entry. Each inference process uses one A100.
[Checkpoint](https://huggingface.co/chunyu-li/LatentSync/tree/aa3ce7aadf81dfa6ce951af5643196293044972e)

Example inputs · [portrait-motion.mp4](portrait-motion.mp4) · [sample-speech.wav](sample-speech.wav)

```bash
bash tianyi/models/latentsync_chunyu/run.sh \
    --video /workspace/tianyi/models/latentsync_chunyu/portrait-motion.mp4 --audio /workspace/tianyi/models/latentsync_chunyu/sample-speech.wav \
    --seed 42 --output /outputs/synced.mp4
```

Place the video and audio in the repository's `outputs/` directory.

```bash
python3 -m evaluation.cremad_syncnet.evaluate --variant chunyu
```

The benchmark uses the same frozen 100 speaker-disjoint CREMA-D clips and
seeds as the ByteDance LatentSync entry. The archived macro mean over 100
per-clip SyncNet LSE-C scores was **6.5872255421**. The original run split
the clips over three independent single-GPU processes.
[CREMA-D](https://github.com/CheyneyComputerScience/CREMA-D/tree/1658cd342dff90010aa843eaeebd53610a08b1dc)
