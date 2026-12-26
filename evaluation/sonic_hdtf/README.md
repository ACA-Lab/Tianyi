# Sonic on HDTF

Run the 100 frozen four-second clips from the repository root:

```bash
python -m evaluation.sonic_hdtf.evaluate
```

The fixtures pin the source URL, reference resolution, crop, time range and seed for every clip. The evaluator downloads the source segments and checks the audio and first frame against the archived inputs. To use exact inputs from the archived run `M001080-sonic-hdtf-100-20261118`, place its `dataset/inputs/` directory in `outputs/sonic_hdtf/inputs/` and pass `--use-prepared`. This also supports replay when a source video is unavailable or requires sign-in.

The archived mean Sync-C was **5.2217026806**, Sync-D **8.6420821571**, absolute offset **1.96 frames** and VBench motion smoothness **0.9965020813**. SyncNet scores each generated video directly. Motion smoothness is reported separately. This is an independent HDTF subset with public source annotations and a frozen selection. [HDTF metadata](https://github.com/MRzzm/HDTF)

## MetaX C500

[Set up Sonic on C500](../../tianyi/platforms/MUXI_C500/sonic/README.md#inference).
The evaluator prepares the 100 image and audio pairs in
[fixtures.json](fixtures.json), generates a video for each pair and writes
the SyncNet results to `outputs/sonic_hdtf_muxic500/syncnet.json`.

```sh
python3 -m evaluation.sonic_hdtf.evaluate_MUXIC500
```

For a paired run, copy the A100 run's `inputs/` directory into
`outputs/sonic_hdtf_muxic500/` and add `--use-prepared`. Both runners check
the first frame and audio against the same fixture hashes. To repeat only
the SyncNet scoring, use `--score-only` with the existing `videos/` directory
in place.

The comparison uses mean Sync-C across all 100 clips. The C500 run scored
**5.26993** on Sync-C and **8.61878** on Sync-D, with a mean absolute offset
of **1.65 frames**.

VBench motion smoothness is a separate A100 measurement. To compute it for
the C500 videos with the same scorer, copy `videos/` to
`outputs/sonic_hdtf_muxic500/` on the A100 host and run from the repository root.

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs/sonic_hdtf_muxic500" \
  bash scripts/run_a100.sh a100-cu117-vbench-custom100 \
  python -m evaluation.sonic_hdtf.score smoothness
```
