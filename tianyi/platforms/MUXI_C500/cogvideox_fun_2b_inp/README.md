# CogVideoX-Fun 2B InP on MetaX C500

CogVideoX-Fun 2B InP uses a reference image as the first frame and generates the next 48 frames from a text prompt. The C500 runner selects PyTorch attention and shares the [A100 configuration](../../../models/cogvideox_fun_2b_inp/config.json) for BF16 inference, 50 DDIM steps and guidance 6.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads the [published weights](https://huggingface.co/alibaba-pai/CogVideoX-Fun-2b-InP) on first use.

Example input · [bear.jpg](../../../models/cogvideox_fun_2b_inp/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/cogvideox_fun_2b_inp/run.sh \
  --image /workspace/tianyi/models/cogvideox_fun_2b_inp/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) generates 15 clips at 672 × 384 and 8 fps with device seeds 42–56. The evaluator computes the mean of ten dimension scores on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cogvideox_fun_2b_inp
```
