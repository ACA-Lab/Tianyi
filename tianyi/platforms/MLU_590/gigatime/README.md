# GigaTIME on MLU590

[GigaTIME](https://github.com/prov-gigatime/GigaTIME) predicts spatial protein
marker maps from H&E-stained tissue images. This adapter uses the original
UNet++ in FP32. It resizes a patch to 512 × 512 and runs four 256 × 256 tiles.
The resulting NumPy array contains 21 marker masks and two background channels.

Build the shared image from the repository root. Request access to the
[author's checkpoint](https://huggingface.co/prov-gigatime/GigaTIME) and set
`HF_TOKEN` using a Hugging Face account with access. The inference script
downloads the pinned weights on its first run.

Example input · [synthetic-he-patch.png](../../../models/gigatime/synthetic-he-patch.png)

```bash
docker build -t tianyi:mlu590-comfyui -f dockerfiles/Dockerfile_MLU590 dockerfiles
bash tianyi/platforms/MLU_590/gigatime/run.sh \
  --image /workspace/tianyi/models/gigatime/synthetic-he-patch.png \
  --output-dir /outputs/gigatime
```

Run the 50-patch evaluation from the repository root.

```bash
python3 evaluation/gigatime_comet/evaluate_MLU590.py --model gigatime
```

The evaluator downloads the author's paired H&E and COMET data. It reports
Pearson correlation of positive pixel counts in 8 × 8 blocks, averaged over
finite patch–marker pairs across the 21 markers. Predictions and
`metrics.json` go to `outputs/gigatime/comet`.
