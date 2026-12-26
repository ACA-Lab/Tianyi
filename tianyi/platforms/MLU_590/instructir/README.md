# InstructIR on MLU590

InstructIR restores an image at its original resolution using a short
instruction. The BGE encoder runs on CPU. The instruction head and image
network run in FP32 on the MLU.

## Inference

Build the shared MLU590 image with the [author's implementation](https://github.com/mv-lab/InstructIR/tree/3c0299ff6dc32cdd218ec02abbb92febab6fcfb2).
Save a photo as `outputs/photo.png` and run from the repository root.
The [A100 configuration](../../../models/instructir/config.json) pins the
[image and language head weights](https://huggingface.co/marcosv/InstructIR/tree/faa7dcfaa04721d7e0e52d4dbef2abb5f5b5d07a)
and [BGE encoder](https://huggingface.co/TaylorAI/bge-micro-v2/tree/3edf6d7de0faa426b09780416fe61009f26ae589).
The first run downloads both repositories' required files.

```bash
bash tianyi/platforms/MLU_590/instructir/run.sh \
    --image /outputs/photo.png --prompt 'Remove the haze from this photo.' \
    --seed 42 --output /outputs/instructir/clear.png
```

The MLU disables TF32 for the first convolution and the channel attention
convolutions. The same setting applies to 32-channel pointwise convolutions
on 1024 × 1024 feature maps.

## Evaluation

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model instructir
```

[ImgEdit Judge](../../../../evaluation/imgedit/README.md) scored the 50
original instructions. The mean was **2.15/5 (0.430)** on MLU590 and
**2.17/5 (0.434)** on A100.
