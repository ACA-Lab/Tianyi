# OnlyFlow on MetaX C500

[OnlyFlow](https://github.com/obvious-research/OnlyFlow) transfers motion
from a source clip to a video guided by a text prompt. RAFT extracts the
motion from 41 evenly spaced frames. The first frame guides the appearance
through IP-Adapter.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The launcher downloads
[OnlyFlow](https://huggingface.co/obvious-research/onlyflow), AnimateDiff v3
and IP-Adapter from Hugging Face, Stable Diffusion 1.5 from ModelScope and
RAFT from PyTorch.

Place a clip with at least 41 frames in `outputs/source.mp4`. Add one line
per clip to `outputs/requests.jsonl` using the container paths below.

```json
{"video":"/outputs/source.mp4","prompt":"A train moving across a snowy valley","seed":42,"output":"/outputs/train.mp4"}
```

```sh
bash tianyi/platforms/MUXI_C500/onlyflow/run.sh --requests /outputs/requests.jsonl
```

The [A100 pipeline](../../../models/onlyflow/infer.py) uses 30 steps and
guidance 7.5 to generate 40 frames at 512 × 512 and 8 fps. On C500, the
flow attention runs in FP32 and source RAFT uses TF32 rounding for 42 convolutions.

## Evaluation

[VACE](../../../../evaluation/onlyflow_vace/README.md) compares motion directions
in the source clips and the lossless generated frames. Each of the ten clips
contributes equally to the final score.

```sh
python3 -m evaluation.onlyflow_vace.evaluate_MUXIC500
```
