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

The author recommends this adapter for 480p. To reproduce the paired run
on A100, set `sampling.size` to `[832, 480]` in the [A100 configuration](../../../models/flow_oil_wan14b/config.json).
The C500 runner already uses that size. Both runs use 12 UniPC steps,
guidance 5 and shift 5. Each clip has nine frames at 8 fps.

## Evaluation

Run the [15-prompt VBench evaluation](../../../../evaluation/vbench_t2v/README.md)
from the repository root.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model flow_oil_wan14b
```
