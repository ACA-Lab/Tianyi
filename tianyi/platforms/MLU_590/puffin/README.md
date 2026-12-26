# Puffin Base on MLU590

The camera-understanding branch estimates roll, pitch and vertical field of
view from a single image. It runs in BF16 and downloads the pinned Puffin,
RADIO and Qwen files from Hugging Face.
[Checkpoint](https://huggingface.co/KangLiao/Puffin/tree/b56171f03e35a0be50b8d8b09dc4ccd09aa679ec)

## Inference

Example input · [castle.jpg](../../../models/puffin/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/puffin/run.sh \
  --image /workspace/tianyi/models/puffin/castle.jpg --output /outputs/camera.json
```

## Evaluation

```sh
python3 evaluation/puffin_und/evaluate_MLU590.py --model puffin
```

The evaluator reports mean absolute errors in degrees on the first three
Puffin-Und images in filename order.
[Dataset](https://huggingface.co/datasets/KangLiao/Puffin-4M/tree/5b947ce126d7fea59b46213f1b2730639521f769/benchmark/Puffin-Und)
