# Wan2.1 Fun InP 14B Q4_K_M on MetaX C500

Wan2.1 Fun InP animates a still image according to a text prompt. The
[shared workflow](../../../models/wan21_fun_inp_14b_q4_k_m/workflow.json)
uses 30 UniPC steps, CFG 5 and shift 5. It produces 49 frames at 832 × 480
and saves the clip at 16 fps.

Build the [C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned card's render node. The launcher downloads the
[Q4_K_M model](https://huggingface.co/city96/Wan2.1-Fun-14B-InP-gguf) and
[UMT5 and VAE weights](https://huggingface.co/Comfy-Org/Wan-2.1) on first use.

Example input · [reference.jpg](../../../models/wan21_fun_inp_14b_q4_k_m/reference.jpg)

```sh
tianyi/platforms/MUXI_C500/wan21_fun_inp_14b_q4_k_m/run.sh \
  --image /workspace/tianyi/models/wan21_fun_inp_14b_q4_k_m/reference.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/swimmer.mp4
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image
and prompt pairs with seeds 42–56. The CPU scorer averages ten dimensions
for this 49-frame Q4_K_M configuration.

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan21_fun_inp_14b_q4_k_m
```
