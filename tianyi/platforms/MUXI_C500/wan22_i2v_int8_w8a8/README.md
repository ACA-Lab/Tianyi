# Wan2.2 I2V 14B INT8 W8A8 on MetaX C500

Wan2.2 animates a reference image with two INT8 experts. Each runs 10 of the 20 UniPC steps with CFG 5 and shift 7. The C500 workflow uses the A100 graph and FP16 sampling. The VAE encodes reference frames on the CPU in FP32 and returns BF16 latents to the card.

## Inference

Build the shared image from the repository root. Choose the render node for your card and place a reference photo in `outputs/reference.jpg`.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
export MUXI_RENDER_DEVICE=/dev/dri/renderD128
bash tianyi/platforms/MUXI_C500/wan22_i2v_int8_w8a8/run.sh \
  --image /outputs/reference.jpg --prompt 'A bear turns toward the river bank.' \
  --seed 42 --output /outputs/bear.mp4
```

The first run downloads the [two experts](https://huggingface.co/berryber09/Wan2.2-I2V-14B-INT8-W8A8/tree/920a8a302fd73af29b700e9d2008acc23df68b92) and [UMT5 and VAE weights](https://huggingface.co/Comfy-Org/Wan_2.1_ComfyUI_repackaged/tree/123acf1cc74bccbb9bfff8ac1ee72edc08c2341d). If access is restricted, set `TIANYI_ASSET_DIR` to the directory containing authorized copies of both experts with the filenames in [config.json](../../../models/wan22_i2v_int8_w8a8/config.json). The output contains 17 frames at 320 × 512 and 8 fps.

## Evaluation

```sh
python3 -m evaluation.vbench_i2v.evaluate_MUXIC500 --model wan22_i2v_int8_w8a8
```

The [VBench-I2V evaluation](../../../../evaluation/vbench_i2v/README.md) scored **0.81499** on C500 and **0.79432** on A100 across 15 clips.
