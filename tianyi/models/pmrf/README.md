# PMRF Blind Face Restoration

The archived run used a single A100, FP32 and 50 rectified-flow steps. The model takes the degraded portrait as its only input. The evaluation recreates the 50 archived degradations from the pinned Commons portrait crops and scores them with the ImgEdit Judge. [Portrait sources and credits](../../../evaluation/commons_portraits/README.md) · [Author code](https://github.com/ohayonguy/PMRF/tree/b6f16a41af45646a6a726f4fd55459b382594633) · [Checkpoint](https://huggingface.co/ohayonguy/PMRF_blind_face_image_restoration/tree/67e0aa382ab4ddc56fdbb576ca8ca5928768113c)

Example input · [degraded.png](degraded.png)

```bash
bash tianyi/models/pmrf/run.sh --image /workspace/tianyi/models/pmrf/degraded.png --output /outputs/restored.png
python3 -m evaluation.pmrf_faces.evaluate --model pmrf
```

The archived score on this face restoration dataset was **0.282** (1.41 ÷ 5).
