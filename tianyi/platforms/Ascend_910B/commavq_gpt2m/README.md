# commaVQ GPT-2 Medium on Ascend 910B

[commaVQ](https://huggingface.co/commaai/commavq-gpt2m) scores the last frame in a 20-frame sequence. The NPZ contains logits and 129 target IDs.

```bash
bash tianyi/platforms/Ascend_910B/commavq_gpt2m/run.sh --frames /workspace/tianyi/models/commavq_gpt2m/road-{00..19}.jpg --output /outputs/next-frame.npz
```

Evaluate 429 windows from [nuScenes mini](https://www.nuscenes.org/nuscenes). The evaluator downloads the validation frames under the nuScenes dataset terms.

```bash
python3 -m evaluation.nuscenes_commavq.evaluate_ascend910b
```
