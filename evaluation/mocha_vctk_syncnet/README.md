# MoCha Demo VCTK15

The run pairs 15 distinct VCTK speakers and utterances with a fixed speaking prompt and seeds 42–56. It uses 50 denoising steps at 832 × 480. Audio determines the frame count up to 129 frames at 24 fps. The VCTK snapshot is pinned by revision and audio hashes. [VCTK](https://huggingface.co/datasets/jspaulsen/vctk/tree/fb74847570d78d2b23e83193d8e55df80e6271b2) · [Cases](cases.json)

```bash
scripts/run_a100.sh a100-cu124-mochabench-syncnet-cpu \
  python -m evaluation.mocha_vctk_syncnet.evaluate --prepare --work-dir /outputs/mocha
GPU_ID=0,1 tianyi/models/mocha_demo/run.sh --requests /outputs/mocha/requests.jsonl
scripts/run_a100.sh a100-cu124-mochabench-syncnet-cpu \
  python -m evaluation.mocha_vctk_syncnet.evaluate --work-dir /outputs/mocha
```

The archived run scored all 15 clips, with mean SyncNet confidence **4.573989** and mean distance **10.191855**. The scorer uses MoChaBench with a 10-frame minimum face track to accommodate these short clips. The scores describe this VCTK subset and short-track protocol. [MoChaBench](https://github.com/congwei1230/MoChaBench/tree/a4508a139a12dc6149964538c9e545563983c698)
