# Wan2.1-Fun-14B-InP on MetaX C500

[Wan2.1-Fun-14B-InP](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-InP/tree/480a40ea72dd5fb2db5e26794902198f1e4be908)
animates a still image from a text prompt. The input supplies both the
first frame and the CLIP image. The runner downloads the model from
Hugging Face and uses the [A100 configuration](../../../models/wan21_fun_14b_inp/config.json).

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node.

Example input · [bear.jpg](../../../models/wan21_fun_14b_inp/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_fun_14b_inp/run.sh \
  --image /workspace/tianyi/models/wan21_fun_14b_inp/bear.jpg \
  --prompt 'a bear catching a fish' \
  --seed 42 --output /outputs/sample.mp4
```

The BF16 pipeline uses model CPU offload, 50 flow-matching steps,
guidance 6 and shift 3. TeaCache skips the first five steps and uses
a threshold of 0.1. The clip contains 49 frames at 640 × 384 and 16 fps.

## Evaluation

[VBench-I2V](../../../../evaluation/vbench_i2v/README.md) downloads 15
image and prompt pairs. Both platforms use seeds 42–56 and average
the ten dimension scores with equal weight.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fun_14b_inp
```
