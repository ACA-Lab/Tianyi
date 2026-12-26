# Asset Harvester on MetaX C500

NVIDIA's Asset Harvester generates 16 views of an object from calibrated
images. TokenGS reconstructs a 3D Gaussian asset and saves it as
`gaussians.ply`. C500 uses the [A100 launcher](../../../models/asset_harvester/infer.py)
with BF16 and CPU offload. The attention layers process queries in chunks,
keeping all keys and values available to each query.

## Inference

Build the [shared C500 image](../whitebox_cartoonizer/README.md) and select a
card.
The first run downloads [Asset Harvester](https://huggingface.co/nvidia/asset-harvester)
and [C-RADIO](https://huggingface.co/nvidia/C-RADIO) from Hugging Face and
the [VAE](https://modelscope.cn/models/mit-han-lab/dc-ae-f32c32-sana-1.0-diffusers)
from ModelScope. The launcher defaults to 30 steps and seed 42 on both platforms.

The example follows [NVIDIA's input format](https://github.com/NVIDIA/asset-harvester/tree/fc581868172b284ca50a1fa70825e73769791713/data_samples/rectified_AV_objects).

Example input · [av-example](../../../models/asset_harvester/av-example/)

```sh
TIANYI_OUTPUT_DIR="$PWD/outputs" bash tianyi/platforms/MUXI_C500/asset_harvester/run.sh \
  --data-root /workspace/tianyi/models/asset_harvester/av-example \
  --output-dir /outputs/asset_harvester
```

## Evaluation

The [AV example](../../../../evaluation/asset_harvester_av/README.md) downloads
one object with two input images and three held-out views. On both platforms
the evaluator uses 10 steps and seed 42. It renders the
reconstructed PLY at the three reference poses and reports the mean PSNR.

```sh
python3 -m evaluation.asset_harvester_av.evaluate_MUXIC500
```
