# Flow Oil Wan 14B

The oil-style adapter merges 400 LoRA pairs into Wan2.1 T2V 14B on CPU. Two A100s shard the transformer, and CPU T5 encodes the prompt. The recorded evaluation passed each prompt through unchanged. [Adapter](https://huggingface.co/latentcat/flow-oil-WAN14BT2V/tree/47971f26352dcaa6995ccbbf43acf344d3e5191d) · [Wan2.1 base](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B/tree/a064a6c71f5be440641209c07bf2a5ce7a2ff5e4)

```sh
bash tianyi/models/flow_oil_wan14b/run.sh --prompt 'a person swimming in ocean' --seed 42 --output /outputs/flow_oil_wan14b/sample.mp4
```

Run `M001071-wan-t2v15-20261124` produced 15 nine-frame clips at 480 × 320 and 8 fps. Each used 12 UniPC steps, guidance 5 and shift 5. The first two clips used four CPU threads. The remaining 13 used twelve threads and reused the negative prompt embedding. All clips decoded. The 16-dimension short-clip VBench proxy averaged **0.564079310715864**. [Evaluation](../../../evaluation/vbench_t2v/README.md)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model flow_oil_wan14b
```
