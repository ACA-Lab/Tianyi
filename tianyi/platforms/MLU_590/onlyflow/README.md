# OnlyFlow on MLU590

[OnlyFlow](https://github.com/obvious-research/OnlyFlow) transfers motion from
a source video to a new scene described by a prompt. RAFT estimates motion
from 41 evenly spaced frames. AnimateDiff uses the motion and the first frame
to generate 40 frames at 512 × 512 and 8 fps.

Place a clip with at least 41 frames at `outputs/source.mp4`. The first run
downloads [OnlyFlow](https://huggingface.co/obvious-research/onlyflow), the
motion adapter and IP-Adapter from Hugging Face, Stable Diffusion 1.5 from
ModelScope and RAFT from PyTorch.

```sh
echo '{"video":"/outputs/source.mp4","prompt":"A sailboat at sunset","seed":42,"output":"/outputs/sailboat.mp4"}' > outputs/requests.jsonl
bash tianyi/platforms/MLU_590/onlyflow/run.sh --requests /outputs/requests.jsonl
```

The [VACE evaluation](../../../../evaluation/onlyflow_vace/README.md)
downloads ten grayscale clips and uses their English prompts and seeds 42–51.
It scores motion direction on the lossless frames and writes the mean and
per-clip scores to `outputs/onlyflow-mlu590/scores.json`.

```sh
python3 evaluation/onlyflow_vace/evaluate_MLU590.py --model onlyflow
```
