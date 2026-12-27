# PMRF blind face restoration

Restore a 512 × 512 portrait in 50 FP32 steps. The first run downloads
[PMRF](https://huggingface.co/ohayonguy/PMRF_blind_face_image_restoration) from Hugging Face.

```bash
tianyi/platforms/Ascend_910B/pmrf/run.sh \
    --image /workspace/tianyi/models/pmrf/degraded.png --output /outputs/restored.png
```

The [evaluation](../../../../evaluation/pmrf_faces/) recreates 50 degraded
[Wikimedia Commons portraits](../../../../evaluation/commons_portraits/)
and scores the restorations with [ImgEdit Judge](https://huggingface.co/datasets/sysuyy/ImgEdit).

```bash
python3 -m evaluation.pmrf_faces.evaluate_ascend910b --model pmrf
```
