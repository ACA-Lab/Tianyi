# LingBot World V2 14B Causal Fast Diffusers on MLU590

[LingBot World V2](https://github.com/Robbyant/lingbot-world-v2) animates a still image from a prompt and a camera path. This example follows the first 61 frames of Example 03 at 16 fps.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The launcher downloads the eight [transformer shards](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast-diffusers/tree/59cccf49f2d2dd27418ae7a04b82b10868d455c2) and the [native T5, tokenizer and VAE](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast/tree/5c33dd40b213598c418fd25bff30fdbd23fd38a7). Four cards share the BF16 transformer. The time projection and output head run in FP32.

Example input · [source.jpg](../../../models/lingbot_world_v2_causal_fast_diffusers/source.jpg)

```bash
MLU_CARDS=0,1,2,3 bash tianyi/platforms/MLU_590/lingbot_world_v2_causal_fast_diffusers/run.sh \
  --image /workspace/tianyi/models/lingbot_world_v2_causal_fast_diffusers/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot-v2.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs with seeds 42–56. The square inputs produce 624 × 624 clips. As on A100, the mean covers nine dimensions. Camera motion is excluded because Example 03 turns right while the camera prompts request a left pan.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model lingbot_world_v2_causal_fast_diffusers
```
