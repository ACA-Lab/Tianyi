# Raulc FLUX OpenPose on MetaX C500

[Raulc's ControlNet](https://huggingface.co/raulc0399/flux_dev_openpose_controlnet)
guides FLUX.1-dev with a pose map and a text prompt. The C500 runner uses
the [A100 sampling settings](../../../models/raulc_flux_openpose/config.json)
and the XLabs XFlux sampler. It generates a 512 × 512 image in BF16 with
20 steps, guidance 4 and ControlNet weight 0.9. Classifier-free guidance
starts at step index 2 with scale 4 and an empty negative prompt.

## Inference

[Build the shared image](../whitebox_cartoonizer/README.md#inference)
on a host with AVX-512 and select the assigned card. The first run downloads
the ControlNet from Hugging Face and the [FLUX.1-dev components](../../../models/xlabs_controlnet/base.json)
from ModelScope. The CPU handles pose features and attention in the
first two double-stream blocks.

Place the [shared A100 math tables](../ctm_lsun_bedroom/README.md#inference)
in `outputs/`. The sampler uses `a100-trig.npz` for the initial noise and
`ctm/ex2.json` and `ctm/ex2.z` for attention.

Example input · [pose.png](../../../models/raulc_flux_openpose/pose.png)

```sh
export TIANYI_ASSET_DIR="$PWD/outputs"
bash tianyi/platforms/MUXI_C500/raulc_flux_openpose/run.sh \
  --image /workspace/tianyi/models/raulc_flux_openpose/pose.png \
  --prompt 'A full-body photo of a person standing with arms slightly out' \
  --seed 42 --output /outputs/person.png
```

## Evaluation

Keep `TIANYI_ASSET_DIR` set. The [COCO OpenPose evaluator](../../../../evaluation/coco_openpose/README.md)
downloads the COCO val2014 annotations, renders the same 100 pose maps
as A100 and scores the generated images with Detectron2. Images without
a detected person contribute zero to mean OKS.

```sh
python3 -m evaluation.coco_openpose.evaluate_MUXIC500 --model raulc_flux_openpose
```
