# Boreal-HL v1

Boreal-HL applies a rank-32 adapter to 200 HunyuanVideo double-block layers at strength 0.6. The recorded run used the native packed PyTorch attention path on one A100 with CPU offload. [Adapter](https://huggingface.co/kudzueye/boreal-hl-v1/tree/e4e1f396fb85804adbb9dc5396ceffe1e1a9b6d4) · [HunyuanVideo](https://huggingface.co/tencent/HunyuanVideo/tree/6204ad6aea1a77ff5aba337c88278bb9500eb37d)

```sh
bash tianyi/models/boreal_hl_v1/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/boreal_hl_v1/sample.mp4
```

Run `M001040-boreal-vbench15-20261123` generated 17 frames at 512 × 512 and 24 fps for each of the 15 frozen VBench prompts. Sampling used 36 steps, guidance 1 and embedded guidance 6. All videos decoded. The 16-dimension short-clip proxy averaged **0.66974060662036**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model boreal_hl_v1
```
