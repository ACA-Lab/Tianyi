# CTM LSUN Bedroom on MLU590

Sony's [Consistency Trajectory Model](https://github.com/sony/ctm/tree/f034847c62532d79939adbe76af9ff33b9d6783d)
generates 256 × 256 bedroom images from noise. The 31,000-step EMA checkpoint
uses one step of the exact sampler. The U-Net runs in FP16 with FP32 inputs
and outputs.

## Inference

Build the [MLU590 image](../../../../dockerfiles/README.md#mlu590-images).
If your shared cache lacks `tianyi/a100-sincos`, generate the tables once
on an A100 and copy that directory to the MLU host's `HF_HOME`.

```bash
python3 -m scripts.build_mlu590_sincos
```

Run from the repository root on MLU590. The first run downloads the
[checkpoint](https://huggingface.co/Sony/ctm-lsun-bedroom/tree/a2f7bafc6c245a31bed9d45c6b1ce84c61ce3220)
from Hugging Face. The example writes `outputs/ctm_lsun_bedroom/0000.png`.

```bash
tianyi/platforms/MLU_590/ctm_lsun_bedroom/run.sh \
    --seed 42 --count 1 --output-dir /outputs/ctm_lsun_bedroom
```

## Evaluation

[Clean-FID](../../../../evaluation/clean_fid/README.md) compares 100 images
(seeds 42–141) with 300 LSUN bedroom validation images. The MLU run used
CPU feature extraction in batches of 32. KID was **0.002141** on MLU590
and **0.002152** on A100. FID was **73.2365** and **73.2974**, respectively.

```bash
python3 evaluation/clean_fid/evaluate_MLU590.py --model ctm_lsun_bedroom
```
