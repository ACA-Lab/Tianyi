# XLabs FLUX ControlNet Canny v2 on MLU590

[Canny v2](https://huggingface.co/XLabs-AI/flux-controlnet-collections) guides FLUX.1-dev with edges from a reference photo. The launcher downloads the [base weights](../../../models/xlabs_controlnet/base.json) from ModelScope and the v2 ControlNet from Hugging Face.

## Inference

The XLabs annotator extracts edges with Canny thresholds 100 and 200. The [sampler](../../../models/xlabs_flux_controlnet_canny_v2/config.json) runs 12 steps at 512 × 512 with guidance 4, true CFG 3 and control weight 0.8.

The noise generator uses the shared A100 sine and cosine tables. For a new cache, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example input · [bench.jpg](../../../models/xlabs_flux_controlnet_canny_v2/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/xlabs_flux_controlnet_canny_v2/run.sh \
  --image /workspace/tianyi/models/xlabs_flux_controlnet_canny_v2/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model xlabs_flux_controlnet_canny_v2
```

[GenEval](../../../../evaluation/geneval/README.md) downloads COCO val2014 photos and prepares 93 single photos and seven composites from the [reference list](../../../../evaluation/geneval/coco_val2014.jsonl). It generates 100 images on MLU590 and scores them on CPU. The mean of the two category accuracies was **0.45625** on MLU590 and **0.46250** on A100.
