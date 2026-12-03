# HiDream-I1-Dev

Generate 1024 × 1024 images in BF16 with 28 FlowMatch LCM steps, shift 6, guidance 0 and a CUDA generator. The A100 run split the transformer across two 40 GB GPUs and encoded each prompt with four encoders in sequence on a third GPU. The tiled, sliced VAE decoded on the first GPU. [Checkpoint](https://modelscope.cn/models/HiDream-ai/HiDream-I1-Dev/files?Revision=8c3fb461f60fe52708d3831e4d949dd264f3c0ad) · [Configuration](config.json)

Accept Meta’s license for the Llama 3.1 8B Instruct text encoder and supply an authorized `HF_TOKEN`. The launcher uses GPUs 0, 1 and 2 by default. Override `GPU_ID` to select another group of three. [Llama 3.1 8B Instruct](https://huggingface.co/meta-llama/Llama-3.1-8B-Instruct/tree/0e9e39f249a16976918f6564b8830bc894c89659)

```sh
bash tianyi/models/hidream_i1_dev/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/hidream_i1_dev/bench.png
```

GenEval accepted 80/80 single-object images and 20/20 two-object images. Mean category accuracy was **1.0** on the frozen first 100 prompts. [GenEval protocol](../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate.py --model hidream_i1_dev
```
