# Qwen-Image-Edit-2511 Style Transfer

The BF16 Qwen-Image-Edit-2511 pipeline loads the step-20 style adapter at weight 1. It takes the two RGB images at their original resolutions, then samples at 768 × 768 with 20 steps, true CFG 1 and a CPU noise generator. [Model weights](https://huggingface.co/dx8152/Qwen-Image-Edit-2511-Style-Transfer/tree/7e215b9ddfcff4903a5aa83c25417955ba73c5ec) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Example inputs · [bench.jpg](bench.jpg) · [flux-clay.jpg](flux-clay.jpg)

```sh
bash tianyi/models/qwen_2511_style_transfer/run.sh \
  --image /workspace/tianyi/models/qwen_2511_style_transfer/bench.jpg \
          /workspace/tianyi/models/qwen_2511_style_transfer/flux-clay.jpg \
  --prompt 'style transfer, apply the style of image 2 to image 1.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.pst50.evaluate --model qwen_2511_style_transfer
```

Run `M000556-edit-01` used one A100-SXM4-40GB and 50 PST50 content/reference pairs, with seeds 42–91. Each request used the instruction “style transfer, Change the style of Figure 1 to the style of Figure 2.” and the Judge saw the original content image, the reference and the generated result in that order. The mean was **2.87/5 (0.574)**. 20 responses violated the Judge’s dimension-order instruction and were retained in the published mean. [PST50 evaluation](../../../evaluation/pst50/README.md)
