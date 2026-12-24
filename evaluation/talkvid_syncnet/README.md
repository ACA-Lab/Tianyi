# TalkVid lip sync

[SyncNet v2](https://github.com/joonson/syncnet_python) scores the longest
eligible face track in each clip. The reported score is mean confidence over
15 clips from the [TalkVid test split](https://huggingface.co/datasets/FreedomIntelligence/TalkVid/tree/11145b122686d7c4d5f7f9294564dd5b467378a7).

## MetaX C500

Use the [shared C500 image](../../dockerfiles/Dockerfile_MUXIC500).
Place the saved outputs under `outputs/soulx_flashhead/talkvid-muxic500/`
in [fixture order](fixtures.csv), from `000/generated.mp4` to
`014/generated.mp4` (seeds 42 through 56). Each clip must include its audio.

~~~sh
python3 -m evaluation.talkvid_syncnet.evaluate_MUXIC500
~~~

Use `--output-dir` to select another clip directory. The CPU scorer downloads
the [SyncNet and face detector weights](https://huggingface.co/lithiumice/syncnet)
on first use and writes per-clip results and averages to `syncnet/metrics.json`
under that directory.
