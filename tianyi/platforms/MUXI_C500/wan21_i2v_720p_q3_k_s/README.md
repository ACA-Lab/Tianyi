# Wan2.1 I2V 720p Q3_K_S on MetaX C500

[Wan2.1 I2V](https://huggingface.co/city96/Wan2.1-I2V-14B-720P-gguf)
animates a still image from a text prompt. The [A100 workflow](../../../models/wan21_i2v_720p_q3_k_s/workflow.json)
loads the Q3_K_S checkpoint with ComfyUI-GGUF and samples in FP16.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The runner downloads the checkpoint, text encoder
and VAE from Hugging Face.

Example input · [bear.jpg](../../../models/wan21_i2v_720p_q3_k_s/bear.jpg)

```sh
bash tianyi/platforms/MUXI_C500/wan21_i2v_720p_q3_k_s/run.sh \
  --image /workspace/tianyi/models/wan21_i2v_720p_q3_k_s/bear.jpg \
  --prompt 'a brown bear in the water with a fish in its mouth' \
  --seed 42 --output /outputs/bear.mp4
```

The workflow uses 30 UniPC steps, the simple schedule, shift 5 and CFG 5.
It encodes 49 frames at 720 × 1280 and 16 fps as H.264.

## Evaluation

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and
prompt pairs with seeds 42–56. The mean across ten dimensions was 0.832830
on C500 and 0.833193 on A100.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_i2v_720p_q3_k_s
```
