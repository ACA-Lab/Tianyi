# Puffin Base on Ascend 910B

Estimate roll, pitch and vertical field of view from [castle.jpg](../../../models/puffin/castle.jpg). The runner downloads [Puffin](https://huggingface.co/KangLiao/Puffin) and its [RADIO](https://huggingface.co/nvidia/C-RADIOv3-H) and [Qwen](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) configuration files.

```bash
bash tianyi/platforms/Ascend_910B/puffin/run.sh --image /workspace/tianyi/models/puffin/castle.jpg --output /outputs/camera.json
```

Measure mean absolute errors on the three [Puffin-Und](https://huggingface.co/datasets/KangLiao/Puffin-4M/tree/5b947ce126d7fea59b46213f1b2730639521f769/benchmark/Puffin-Und) examples.

```bash
python3 -m evaluation.puffin_und.evaluate_ascend910b
```
