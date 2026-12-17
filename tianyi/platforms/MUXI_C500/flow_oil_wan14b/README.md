# Flow Oil Wan 14B on MetaX C500

[Flow Oil](https://huggingface.co/latentcat/flow-oil-WAN14BT2V) gives
[Wan2.1 T2V 14B](https://huggingface.co/Wan-AI/Wan2.1-T2V-14B) an oil-painting
style. The runner merges the LoRA on the CPU and shards the transformer across
two C500 cards. It downloads both checkpoints from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500). Set
`MUXI_RENDER_DEVICES` to the two assigned render nodes, separated by a comma.

```sh
bash tianyi/platforms/MUXI_C500/flow_oil_wan14b/run.sh \
  --prompt "a person swimming in ocean" --seed 42 --output /outputs/oil.mp4
```

The author recommends 480p. Both platforms used 832 × 480, 12 UniPC steps,
guidance 5 and shift 5 for the comparison. Each clip has nine frames at 8 fps.

## Evaluation

The [VBench guide](../../../../evaluation/vbench_t2v/README.md#flow-oil-wan-14b-on-metax-c500)
covers the 15 prompts and the matching A100 run at 832 × 480.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model flow_oil_wan14b
```
