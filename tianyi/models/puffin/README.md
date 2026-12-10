# Puffin Base camera understanding

The launcher runs the camera-understanding branch in BF16 on one A100. It downloads the pinned Puffin checkpoint and the RADIO and Qwen configuration files from Hugging Face. The model estimates roll, pitch and vertical field of view from the image. [Puffin checkpoint](https://huggingface.co/KangLiao/Puffin/tree/b56171f03e35a0be50b8d8b09dc4ccd09aa679ec) · [Author implementation](https://github.com/KangLiao929/Puffin/tree/c6d9ae5e63bc79d5d01554235b7c1d3772c327c8/Puffin)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/puffin/run.sh --image /workspace/tianyi/models/puffin/castle.jpg --output /outputs/camera.json
python3 -m evaluation.puffin_und.evaluate
```

The archived three-image Puffin-Und subset gave mean absolute errors of **1.037054° roll**, **1.28916° pitch** and **0.90718° vertical field of view**. The subset uses the first three images in filename order. [Puffin-Und](https://huggingface.co/datasets/KangLiao/Puffin-4M/tree/5b947ce126d7fea59b46213f1b2730639521f769/benchmark/Puffin-Und)
