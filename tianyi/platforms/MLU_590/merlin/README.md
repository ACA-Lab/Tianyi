# Merlin on MLU590

[Merlin](https://github.com/StanfordMIMI/Merlin) embeds 3D CT volumes and text.
This FP32 adapter compares each vertebral crop with four fracture prompts
and four negative prompts. It uses a supplied vertebral segmentation mask
to locate the crops.

Build the shared image and place a CT and its matching mask in `outputs/`.
The runner downloads the pinned Merlin checkpoint and tokenizer from
Hugging Face.

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/merlin/run.sh \
  --image /outputs/ct.nii.gz --mask /outputs/vertebra_mask.nii.gz \
  --output /outputs/merlin.json
```

```bash
python3 evaluation/verse19_fracture/evaluate_MLU590.py --model merlin
```

The evaluation downloads the VerSe 2019 test split and the official Genant
reference grades. It reports binary F1 over 319 graded vertebrae from 34 CTs
with ground-truth mask localization. Outputs are written to
`outputs/merlin/verse19`.
