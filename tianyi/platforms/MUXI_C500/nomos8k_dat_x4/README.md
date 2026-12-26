# 4xNomos8kDAT on MetaX C500

4xNomos8kDAT is a dual aggregation transformer for 4× photo super-resolution. The C500 runner uses Spandrel to load the same Hugging Face checkpoint as A100. Both platforms process whole RGB images in FP32. [Published checkpoint](https://huggingface.co/Phips/4xNomos8kDAT/tree/b727ff61e956d7c170b0a00f6c5f86efb75ea190)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node.

Example input · [bench-128.png](../../../models/nomos8k_dat_x4/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/nomos8k_dat_x4/run.sh \
  --image /workspace/tianyi/models/nomos8k_dat_x4/bench-128.png \
  --output /outputs/restored.png
```

The [DIV2K benchmark](../../../../evaluation/div2k_dat/README.md) uses 100 fixed center crops and reports RGB PSNR, SSIM and paired KID. The archived mean PSNR was 25.0342 dB on C500 and 25.0337 dB on A100.

```sh
python3 -m evaluation.div2k_dat.evaluate_MUXIC500 --model nomos8k_dat_x4
```
