# LingBot World V2 Causal Fast on MetaX C500

[LingBot World V2](https://github.com/Robbyant/lingbot-world-v2) animates a still image along a camera trajectory. This 14B model uses the first 61 poses of Example 03 and generates video at 16 fps. It follows the [A100 configuration](../../../models/lingbot_world_v2_causal_fast/config.json), with four sampling steps per chunk and BF16 attention. A single C500 processes five groups of attention heads and keeps the self-attention cache in host memory between blocks.

## Inference

Build the shared C500 image and select one render node. The first run downloads the [native checkpoint](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast/tree/5c33dd40b213598c418fd25bff30fdbd23fd38a7).

Example input · [source.jpg](../../../models/lingbot_world_v2_causal_fast/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lingbot_world_v2_causal_fast/run.sh \
  --image /workspace/tianyi/models/lingbot_world_v2_causal_fast/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot-v2.mp4
```

## Evaluation

Run the [VBench I2V nine-dimension proxy](../../../../evaluation/vbench_i2v/README.md) on the same 15 image and prompt pairs as A100. The fixed trajectory turns opposite to the requested left pan, so the proxy excludes camera motion.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_v2_causal_fast
```
