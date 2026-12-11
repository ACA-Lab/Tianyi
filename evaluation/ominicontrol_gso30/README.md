# OminiControl GSO-30 subject retrieval

The exploratory subset uses 30 Google Scanned Objects from the 2021 IBRNet RGB-D release. Each object has one conditioning view and 15 evenly spaced gallery views. The shared prompt places the subject in a new scene, and the different gallery viewpoints test whether object identity is recognizable across views. Training overlap is unknown. Google LLC (2020), CC BY 4.0. [IBRNet renderings](https://github.com/googleinterns/IBRNet#e-google-scanned-objects)

```bash
scripts/run_a100.sh a100-cu124-ominicontrol-eval python -m evaluation.ominicontrol_gso30.evaluate prepare --work-dir /outputs/ominicontrol_gso30
GPU_ID=0 tianyi/models/ominicontrol_subject/run.sh --requests /outputs/ominicontrol_gso30/requests_0.json &
first=$!
GPU_ID=1 tianyi/models/ominicontrol_subject/run.sh --requests /outputs/ominicontrol_gso30/requests_1.json &
second=$!
wait "$first" && wait "$second" &&
  scripts/run_a100.sh a100-cu124-ominicontrol-eval python -m evaluation.ominicontrol_gso30.evaluate score --work-dir /outputs/ominicontrol_gso30
```

Preparation downloads the 7.48 GB source archive. Each inference worker uses one A100. The two shards cover all 30 queries with seeds 42–71. See the [model instructions](../../tianyi/models/ominicontrol_subject/) for access to the base weights.

Scoring uses normalized [DINOv2-large](https://huggingface.co/facebook/dinov2-large) CLS embeddings on CPU. Each object is ranked by its best cosine match across the 15 views. `metrics.json` records top-1 accuracy, mean reciprocal rank, mean correct-vs-best-incorrect cosine margin and per-query scores. The archived top-1 was **25/30 (0.8333333333333334)**.

## MetaX C500

Set `MUXI_RENDER_DEVICE` to the allocated card's render node and follow the [C500 model instructions](../../tianyi/platforms/MUXI_C500/ominicontrol_subject/) for access to FLUX.1-dev.

```bash
python -m evaluation.ominicontrol_gso30.evaluate_MUXIC500
```

The evaluator downloads the same IBRNet archive, runs all 30 requests in order on one card and scores the PNGs with DINOv2-large on CPU. Results are written to `outputs/ominicontrol-gso30/muxic500/metrics.json`. Use `--score-only` with an existing output directory to score the saved images. The accepted C500 run retrieved **24/30** objects at rank one, compared with **25/30** on A100.
