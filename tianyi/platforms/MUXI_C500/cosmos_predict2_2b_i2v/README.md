# Cosmos Predict2 2B Video2World on MetaX C500

Built on NVIDIA Cosmos. [Video2World](https://huggingface.co/nvidia/Cosmos-Predict2-2B-Video2World/tree/f50c09f5d8ab133a90cac3f4886a6471e9ba3f18)
animates a reference image from a text prompt. The [A100 configuration](../../../models/cosmos_predict2_2b_i2v/config.json)
uses BF16, model CPU offload, 35 steps and guidance 7. The output contains
93 frames at 1280 × 704 and 16 fps.

## Inference

Accept the Hugging Face terms for the model and [Cosmos Guardrail](https://huggingface.co/nvidia/Cosmos-1.0-Guardrail).
Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500),
set `HF_TOKEN` and select the assigned render node with `MUXI_RENDER_DEVICE`.
The runner downloads the weights on first use.

Example input · [bench.jpg](../../../models/cosmos_predict2_2b_i2v/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/cosmos_predict2_2b_i2v/run.sh \
  --image /workspace/tianyi/models/cosmos_predict2_2b_i2v/bench.jpg \
  --prompt 'Camera slowly moves left.' \
  --seed 42 --output /outputs/cosmos.mp4
```

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) runs 15 image
and prompt pairs with CPU seeds 42–56. The native guardrail refused
fixture 014 on both platforms. The evaluator checks the refusal and
scores the other 14 videos on CPU.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model cosmos_predict2_2b_i2v
```
