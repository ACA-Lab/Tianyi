# FastHunyuan Q4_0

Generate 97 frames at 960 × 544 and 24 fps with the Q4_0 FastHunyuan transformer, CLIP-L, FP8 LLaVA and the BF16 Hunyuan VAE. The graph uses six Euler steps with the simple schedule, CFG 7 and shift 17 on one A100. The archived encoder reported a missing CLIP text projection. The native Hunyuan conditioning path used here returns the pooled representation before that projection. [Publisher weights](https://huggingface.co/city96/FastHunyuan-gguf/tree/d76ab5a3db63330e1d2dfb3f3efe0a2e4636b3e7) · [Graph](workflow.json)

```sh
bash tianyi/models/fast_hunyuan_q4_0/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/fast_hunyuan_q4_0/sample.mp4
```

Run `M000353-FastHunyuan-GGUF-VBench15-20261123` decoded all 15 videos. Its 16-dimension VBench proxy score was **0.606210** using one sample per prompt. [Frozen inputs and evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model fast_hunyuan_q4_0
```
