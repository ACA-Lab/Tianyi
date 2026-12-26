# Wan2.2 Fun 5B Control on MetaX C500

Wan2.2 Fun 5B Control animates a reference image using a prompt and the [author’s pose video](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/asset/pose.mp4). The C500 runner uses the [A100 settings](../../../models/wan22_fun_5b_control/config.json) for BF16 inference with TeaCache, 40 flow-matching steps, guidance 6 and shift 5.

## Inference

The [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) includes the pose video. Set `MUXI_RENDER_DEVICE` to your allocated render node. The runner downloads the [weights](https://huggingface.co/alibaba-pai/Wan2.2-Fun-5B-Control) on first use.

Example input · [bear.jpg](../../../models/wan22_fun_5b_control/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan22_fun_5b_control/run.sh \
  --image /workspace/tianyi/models/wan22_fun_5b_control/bear.jpg \
  --prompt 'a brown bear in the water' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 clips with seeds 42–56. Each clip contains 121 frames at 704 × 1280 and 24 fps. The evaluator averages the ten dimension scores.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_fun_5b_control
```
