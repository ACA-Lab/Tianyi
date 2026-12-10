# ARPG-XXL on MetaX C500

ARPG-XXL generates 256 × 256 images conditioned on ImageNet class IDs. The
launcher uses the shared C500 Docker image and downloads the
[ARPG checkpoint](https://huggingface.co/hp-l33/ARPG/tree/16d0288afb4154053741243c053950554ace4663)
and [LlamaGen VQ-16 decoder](https://huggingface.co/FoundationVision/LlamaGen/tree/81e41139272c038412e4fe8f1c52a51ebbf95b8b)
from Hugging Face.

Both platforms retain FP32 weights and FP16 autocast. The sampler uses 64
steps, constant guidance 4, the arccos schedule, temperature 1 and top-k 600.

```sh
bash tianyi/platforms/MUXI_C500/arpg/run.sh --class-id 207 --output-dir /outputs/arpg
```

The [ImageNetV2 evaluation](../../../../evaluation/arpg_imagenetv2/README.md)
generates 10,000 images and reports FID and KID.

```sh
python3 -m evaluation.arpg_imagenetv2.evaluate_MUXIC500
```
