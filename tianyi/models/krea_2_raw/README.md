# Krea 2 Raw

The GenEval run used the original Raw checkpoint at 512 × 512 with 50 FlowMatch Euler steps, guidance 7.5 and an empty negative prompt. The FP16 transformer and FP32 VAE share the first A100. The FP16 Qwen3-VL text encoder runs on the second. Accept the publisher’s terms and provide `HF_TOKEN` to download the gated model. [Checkpoint](https://huggingface.co/krea/Krea-2-Raw/tree/6b0ece7fffb640c5e3bcbe0a7f10f66b8e60a603)

```sh
GPU_ID=0,1 bash tianyi/models/krea_2_raw/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/krea_2_raw/bench.png
```

GenEval accepted 79/80 single-object and 19/20 two-object outputs. The category mean was **0.96875** across the 100 prompts, with CPU seeds 42–141. [Evaluation](../../../evaluation/geneval/README.md)

```sh
GPU_ID=0,1 python3 evaluation/geneval/evaluate.py --model krea_2_raw
```
