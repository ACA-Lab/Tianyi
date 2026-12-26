# HY-OmniWeaving on MetaX C500

HY-OmniWeaving animates a reference image using a text prompt. The [A100 settings](../../../models/hy_omniweaving/config.json) use 50 steps, flow shift 7 and guidance 6. The C500 runs the BF16 transformer with FlashAttention 2 and the FP16 VAE. It offloads four transformer blocks at a time.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to your allocated render node. The first run downloads [HY-OmniWeaving](https://huggingface.co/tencent/HY-OmniWeaving) and [Qwen2.5-VL](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct) from Hugging Face and the auxiliary encoders from ModelScope.

Example input · [bench.jpg](../../../models/hy_omniweaving/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/hy_omniweaving/run.sh \
  --image /workspace/tianyi/models/hy_omniweaving/bench.jpg \
  --prompt 'The camera slowly moves toward the subject.' \
  --seed 42 --output /outputs/subject.mp4
```

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 square inputs and seeds 42 through 56. Each clip contains 81 frames at 640 × 640 and 16 fps. Scoring runs on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model hy_omniweaving
```
