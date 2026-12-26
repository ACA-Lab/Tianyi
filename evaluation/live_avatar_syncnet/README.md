# Live-Avatar lip sync on StreamEval

The evaluation uses seven portrait and speech pairs from [StreamEval](https://huggingface.co/datasets/StreamEval/StreamEval/tree/9cde56a10e3a5b081bff07b5d634564c8c974cd3) (CC BY 4.0). [The case list](cases.json) fixes the motion instructions and input order. Both platforms use seeds 42–48 and generate 512 × 512 videos at 25 fps for these square inputs.

## MetaX C500

Run from the repository root with one allocated card. The evaluator downloads the inputs, runs [Live-Avatar](../../tianyi/platforms/MUXI_C500/live_avatar/README.md) and scores the videos against their original audio.

```sh
python3 -m evaluation.live_avatar_syncnet.evaluate_MUXIC500
```

To score existing videos and audio in `outputs/live_avatar`, append `--score-only`. The evaluator writes per-clip results and means to `outputs/live_avatar/metrics.json`.

## A100

```sh
GPU_ID=0,1,2,3 python3 -m evaluation.live_avatar_syncnet.evaluate
```

[MoChaBench SyncNet](https://github.com/congwei1230/MoChaBench/tree/a4508a139a12dc6149964538c9e545563983c698) uses tracks of at least 10 frames and downloads the [scoring weights](https://huggingface.co/ByteDance/LatentSync/tree/405eda8eab9f65c1a6e0c292a5dee5a08089e2ae/auxiliary). All seven clips had an eligible face track.

| Platform | Mean confidence | Mean distance |
| --- | ---: | ---: |
| C500 | 5.788010 | 8.888345 |
| A100 | 5.691693 | 9.016857 |

These exploratory scores measure short-track synchronization. SyncNet validity for the animated styles in this subset remains unverified.
