# FLUX.2 Klein Blueprint Wireframe on MLU590

The [Blueprint Wireframe LoRA](https://huggingface.co/DeverStyle/Flux.2-Klein-Loras/tree/96237bf014e53e2baf24e3b756cdf20c4ca18953)
edits an RGB reference image with FLUX.2 Klein 9B. It uses the LoRA at scale
1.0 with four BF16 sampling steps and guidance 1. Accept the license for
the [base model](https://huggingface.co/black-forest-labs/FLUX.2-klein-9B/tree/92196c8e11f7b6cf2b7493e037d8c5345c559216)
and export `HF_TOKEN` to download it.

Example input · [castle.jpg](../../../models/klein_blueprint_wireframe/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/klein_blueprint_wireframe/run.sh \
  --image /workspace/tianyi/models/klein_blueprint_wireframe/castle.jpg \
  --prompt 'dvr_wf_style, render this building as a blueprint.' \
  --seed 42 --output /outputs/blueprint.png
```

ImgEdit downloads 50 reference images and their instructions and runs the
same pipeline before scoring the edits.

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_blueprint_wireframe
```
