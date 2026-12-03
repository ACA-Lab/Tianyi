# PixelDiT-1300M-1024px

PixelDiT samples RGB pixels directly with a BF16 model on one A100. The published run used 50 multistep flow DPM-Solver steps, guidance 2.75, 1024 × 1024 resolution and the negative prompt `low quality, blurry, distorted`. The original inference script writes JPEG. Tianyi decodes that image and saves RGB PNG for evaluation. [Model weights](https://huggingface.co/nvidia/PixelDiT-1300M-1024px/tree/7c63b99a7a399918a1d6478b095698a65f664847) · [Gemma encoder](https://huggingface.co/Efficient-Large-Model/gemma-2-2b-it/tree/569d9809d0c8b6722d4d31b5a77a2ec7a400650a)

The CUDA 12.4 image includes NVIDIA's original PixelDiT code and license in `/opt/tianyi/pixeldit`. The NVIDIA Source Code License allows research and evaluation uses only. The weights and Gemma encoder retain their publishers’ respective terms. [Source code license](https://github.com/NVlabs/PixelDiT/blob/41f73006ae532b0b41fee72b181dc22891a5a01a/LICENSE) · [Weight license](https://huggingface.co/nvidia/PixelDiT-1300M-1024px/blob/7c63b99a7a399918a1d6478b095698a65f664847/LICENSE)

```sh
bash tianyi/models/pixeldit_1300m_1024/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/pixeldit_1300m_1024/bench.png
```

GenEval accepted 78/80 single-object and 17/20 two-object outputs, giving a category mean of **0.9125**. The 100 requests use CUDA seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model pixeldit_1300m_1024
```
