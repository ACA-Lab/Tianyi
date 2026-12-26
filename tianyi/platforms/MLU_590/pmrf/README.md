# PMRF Blind Face Restoration on MLU590

[PMRF](https://github.com/ohayonguy/PMRF) restores a degraded portrait by estimating a clean face and refining it with rectified flow. The model takes one image and ignores text instructions. The launcher downloads the [FP32 checkpoint](https://huggingface.co/ohayonguy/PMRF_blind_face_image_restoration) and runs 50 flow steps on one MLU590.

## Inference

Use a 512 × 512 portrait. To match the initial noise, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and share `$HF_HOME/tianyi/a100-sincos` with the MLU host.

Example input · [degraded.png](../../../models/pmrf/degraded.png)

```sh
bash tianyi/platforms/MLU_590/pmrf/run.sh \
  --image /workspace/tianyi/models/pmrf/degraded.png --seed 42 \
  --output /outputs/restored.png
```

## Evaluation

The evaluation recreates 50 degraded inputs from [Wikimedia Commons portraits](../../../../evaluation/commons_portraits/README.md) and checks their pixels before restoration. ImgEdit Judge receives the restoration instruction and both images. The normalized scores were **0.282** on A100 and **0.284** for MLU590 outputs.

```sh
python3 evaluation/pmrf_faces/evaluate_MLU590.py --model pmrf
```
