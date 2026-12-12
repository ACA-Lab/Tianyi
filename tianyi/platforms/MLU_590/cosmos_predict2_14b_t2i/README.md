# Cosmos Predict2 14B on MLU590

[NVIDIA Cosmos Predict2](https://huggingface.co/nvidia/Cosmos-Predict2-14B-Text2Image)
generates a single image from a text description. The first card runs the
FP16 transformer and decodes the image with a tiled FP32 VAE. The second
card runs the FP16 T5 text encoder.

## Inference

From the repository root, use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
The first run downloads the [ModelScope checkpoint](https://modelscope.cn/models/nv-community/Cosmos-Predict2-14B-Text2Image).
Set `MLU_CARDS` to the two card indices in transformer and text encoder order.

```sh
MLU_CARDS=0,1 bash tianyi/platforms/MLU_590/cosmos_predict2_14b_t2i/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

The [A100 configuration](../../../models/cosmos_predict2_14b_t2i/config.json)
uses 512 × 512 output, 50 steps, guidance 7.5 and an empty negative prompt.
[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with CPU seeds 42–141.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model cosmos_predict2_14b_t2i
```
