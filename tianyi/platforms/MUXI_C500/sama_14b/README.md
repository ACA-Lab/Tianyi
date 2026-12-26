# SAMA-14B on MetaX C500

[SAMA-14B](https://huggingface.co/syxbb/SAMA-14B) edits a video from a text
instruction. It can add, remove or replace an object, or change the style of
the scene. The C500 runner uses the [A100 sampler](../../../models/sama_14b/infer.py)
with BF16 weights, 50 steps, guidance 5 and tiled decoding.

## Inference

Build the [shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads
SAMA and the [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B)
from Hugging Face.

Place a clip in `outputs/source.mp4`. The runner reads up to 49 frames and
writes the edited video to `outputs/edited.mp4` at the source frame rate.

```sh
bash tianyi/platforms/MUXI_C500/sama_14b/run.sh --source /outputs/source.mp4 \
  --prompt 'Replace the green leaf with a red flower.' --seed 42 \
  --output /outputs/edited.mp4
```

## Evaluation

The [ReCo-Bench evaluator](../../../../evaluation/sama_reco_bench/README.md)
runs 20 edits and reports how closely eight frames per clip match the instruction.

```sh
python3 -m evaluation.sama_reco_bench.evaluate_MUXIC500
```
