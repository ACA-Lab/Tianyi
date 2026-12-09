# LatentSync (chunyu-li) on MetaX C500

LatentSync adjusts lip movements in a source video to match a speech track.
This launcher uses the same pinned chunyu-li checkpoint as A100. It runs in
FP16 with 20 DDIM steps, guidance 1.5, 25 fps video, and 16 kHz audio.
[Checkpoint](https://huggingface.co/chunyu-li/LatentSync/tree/aa3ce7aadf81dfa6ce951af5643196293044972e)

Use the shared C500 image, set `MUXI_RENDER_DEVICE` to the allocated render
node, and put the source video and audio in the mounted output directory.
Model files are downloaded on first use.

```sh
bash tianyi/platforms/MUXI_C500/latentsync_chunyu/run.sh \
  --video /outputs/source.mp4 --audio /outputs/speech.wav \
  --seed 42 --output /outputs/synced.mp4
```

The evaluation downloads the 100 fixed CREMA-D clips and scores each generated
video with SyncNet v2. The C500 acceptance mean LSE-C was **6.601528**.
[CREMA-D protocol](../../../../evaluation/cremad_syncnet/README.md)

```sh
python3 -m evaluation.cremad_syncnet.evaluate_MUXIC500 --variant chunyu
```
