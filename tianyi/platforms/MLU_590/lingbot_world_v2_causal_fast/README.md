# LingBot World V2 14B Causal Fast on MLU590

[LingBot World V2](https://github.com/Robbyant/lingbot-world-v2) animates a still image from a text prompt and a camera path. This checkpoint follows the first 61 frames of the author's Example 03 at 16 fps.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads the [checkpoint](https://huggingface.co/robbyant/lingbot-world-v2-14b-causal-fast/tree/5c33dd40b213598c418fd25bff30fdbd23fd38a7). The BF16 model runs on five cards. The CPU handles the double-precision time and rotary embeddings and the flow-to-sample conversion.

Example input · [source.jpg](../../../models/lingbot_world_v2_causal_fast/source.jpg)

```bash
MLU_CARDS=0,1,2,3,4 bash tianyi/platforms/MLU_590/lingbot_world_v2_causal_fast/run.sh \
  --image /workspace/tianyi/models/lingbot_world_v2_causal_fast/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot-v2.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs with seeds 42–56. The square inputs produce 624 × 624 clips. As on A100, only the first sample uses model offload. The score averages nine dimensions. Camera motion is excluded because Example 03 turns right while the five camera prompts ask for a left pan.

```bash
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model lingbot_world_v2_causal_fast
```
