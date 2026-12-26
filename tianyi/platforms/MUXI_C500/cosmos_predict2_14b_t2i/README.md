# Cosmos Predict2 14B Text2Image on MetaX C500

[NVIDIA Cosmos Predict2](https://huggingface.co/nvidia/Cosmos-Predict2-14B-Text2Image)
generates images from text. The C500 runs the T5 encoder, denoiser and VAE
on one card. It uses the [A100 recipe](../../../models/cosmos_predict2_14b_t2i/README.md)
with FP16 text encoding and sampling, FP32 decoding, 50 steps and guidance 7.5.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md). The launcher
downloads the [checkpoint](https://modelscope.cn/models/nv-community/Cosmos-Predict2-14B-Text2Image)
from ModelScope. This command writes a 512 × 512 image to `outputs/bench.png`.

```sh
bash tianyi/platforms/MUXI_C500/cosmos_predict2_14b_t2i/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The score averages single-object and two-object accuracy.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model cosmos_predict2_14b_t2i
```
