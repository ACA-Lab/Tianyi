# Sonic on HDTF

Run the 100 frozen four-second clips from the repository root:

```bash
python -m evaluation.sonic_hdtf.evaluate
```

The fixtures pin the source URL, reference resolution, crop, time range and seed for every clip. The evaluator downloads the source segments and checks the audio and first frame against the archived inputs. To use exact inputs from the archived run `M001080-sonic-hdtf-100-20261118`, place its `dataset/inputs/` directory in `outputs/sonic_hdtf/inputs/` and pass `--use-prepared`. This also supports replay when a source video is unavailable or requires sign-in.

The archived mean Sync-C was **5.2217026806**, Sync-D **8.6420821571**, absolute offset **1.96 frames** and VBench motion smoothness **0.9965020813**. SyncNet scores each generated video directly. Motion smoothness is reported separately. This is an independent HDTF subset with public source annotations and a frozen selection. [HDTF metadata](https://github.com/MRzzm/HDTF)

## MetaX C500

Build the shared C500 image and set `MUXI_RENDER_DEVICE`. The evaluator
downloads the published HDTF clips, prepares the same 100 portrait and
audio pairs as A100, and runs the same SyncNet scorer. Use
`--use-prepared` to work with previously prepared inputs or `--score-only`
to score existing videos. [C500 inference](../../tianyi/platforms/MUXI_C500/sonic/README.md)

```sh
python3 -m evaluation.sonic_hdtf.evaluate_MUXIC500
```
