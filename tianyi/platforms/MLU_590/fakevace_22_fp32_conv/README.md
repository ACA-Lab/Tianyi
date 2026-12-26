# FakeVace2.2 on MLU590

[FakeVace2.2](https://huggingface.co/CCP6/FakeVace2.2/tree/3e81b34645e875af8a98e4a878e53560e38c7908)
generates an 81-frame video from a text prompt at 832 × 480 and 16 fps.
The [workflow](../../../../tianyi/models/fakevace_22/workflow.json) runs 20 Euler steps
with the high-noise model and 20 with the low-noise model. Both use shift 5
and guidance 5.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md) and run from the repository
root. The launcher downloads both FP16 checkpoints and the [UMT5 encoder and Wan VAE](https://huggingface.co/Comfy-Org/Wan-2.1/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d)
from Hugging Face. This preset disables TF32 in the ComfyUI process so the
patch embeddings use FP32 convolutions on both platforms.

```sh
bash tianyi/platforms/MLU_590/fakevace_22_fp32_conv/run.sh \
    --prompt 'a car driving down a road' --seed 42 --output /outputs/sample.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses 15 text prompts with seeds
42–56 and reports the mean of 16 dimension scores.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model fakevace_22_fp32_conv
```
