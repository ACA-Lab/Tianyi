# CTM LSUN Bedroom on MetaX C500

[Sony CTM](https://github.com/sony/ctm) generates 256 × 256 bedroom
images from seeded noise. This runner uses the same FP16 U-Net and one-step
exact sampler as the A100 runner. It downloads the [31,000-step EMA
checkpoint](https://huggingface.co/Sony/ctm-lsun-bedroom) on first use.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference) and set
`MUXI_RENDER_DEVICE` to the assigned render node. Some layers run on the host
CPU and require AVX2 and FMA.

Export the math tables once on an A100. They capture rounding for the
functions used in the U-Net and the [initial noise](../pyramid_flow_sd3/README.md#inference).

```sh
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.pyramid_flow_sd3.capture_trig
bash scripts/run_a100.sh a100-cu124 python3 -m tianyi.platforms.MUXI_C500.ctm_lsun_bedroom.capture /outputs/ctm
```

Copy `outputs/a100-trig.npz` and `outputs/ctm/` to the same locations on
the C500 host.

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/ctm_lsun_bedroom/run.sh \
  --seed 42 --count 1 --output-dir /outputs/bedrooms
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. [Clean-FID](../../../../evaluation/clean_fid/README.md)
compares 100 images from seeds 42–141 with the 300 LSUN bedroom validation
images. The primary metric is KID.

```sh
python3 -m evaluation.clean_fid.evaluate_MUXIC500 --model ctm_lsun_bedroom
```
