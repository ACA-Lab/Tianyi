# LingBot World V2 14B Causal Fast Diffusers on C500

LingBot animates a still image along a camera path. The launcher downloads
the [Diffusers transformer](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers)
and the [native T5 encoder, tokenizer and VAE](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast)
from Hugging Face. The [A100 pipeline](../../../models/lingbot_world_v2_causal_fast_diffusers/README.md)
uses four ranks with DiT FSDP and Ulysses. Both platforms follow the first
61 frames of the author's Example 03 at 16 fps.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICES` to the four allocated render nodes, separated by commas.

Example input · [source.jpg](../../../models/lingbot_world_v2_causal_fast_diffusers/source.jpg)

```sh
bash tianyi/platforms/MUXI_C500/lingbot_world_v2_causal_fast_diffusers/run.sh \
  --image /workspace/tianyi/models/lingbot_world_v2_causal_fast_diffusers/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot-v2-diffusers.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and
prompt pairs with seeds 42–56. The CPU evaluator averages nine dimensions.
It excludes camera motion because Example 03 turns opposite to the five
left-pan prompts.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model lingbot_world_v2_causal_fast_diffusers
```
