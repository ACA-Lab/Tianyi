# Arc2Face on MLU590

[Arc2Face](https://github.com/foivospar/Arc2Face/tree/8f3acd701d17fda7fde4c9f1d170fc88fecbe9ad) generates a portrait from the largest face in a reference image. It uses the [Arc2Face checkpoint](https://huggingface.co/FoivosPar/Arc2Face/tree/321709b2e9697ea2a5bd06c8a51b340592333e1e) and SD 1.5 components from ModelScope. Both platforms use FP16, DPM-Solver++ Multistep, 25 steps and guidance scale 3.

## Inference

The shared MLU590 image downloads the weights on first use. To match A100 noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example input · [portrait.jpg](../../../models/arc2face/portrait.jpg)

```bash
bash tianyi/platforms/MLU_590/arc2face/run.sh \
  --image /workspace/tianyi/models/arc2face/portrait.jpg --seed 42 \
  --output /outputs/portrait.png
```

## Evaluation

```bash
python3 evaluation/arc2face_identity/evaluate_MLU590.py --model arc2face
```

The [identity benchmark](../../../../evaluation/arc2face_identity/README.md) downloads 48 Wikimedia Commons portraits. The MLU generates one image per portrait with seeds 42–89. The CPU scorer compares IR-SE50 features and counts missed detections as zero. The mean and per-image scores are in `outputs/arc2face-identity-mlu590/metrics.json`.
