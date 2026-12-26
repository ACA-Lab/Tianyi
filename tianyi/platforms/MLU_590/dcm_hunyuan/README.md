# DCM Hunyuan on MLU590

[DCM](https://github.com/Vchitect/DCM) distills HunyuanVideo into a four-step
text-to-video model. It generates 29 frames at 1280 × 720 and 24 fps.

## Inference

Use the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images)
from the repository root. The first run downloads the
[DCM_HY checkpoint](https://huggingface.co/cszy98/DCM/tree/91f83b8c25fa152a7467ca8ad840995742a327e7/DCM_HY).
The [A100 launcher](../../../models/dcm_hunyuan/infer.py) passes the same
prompt, seed and sampling settings to both platforms. The sampler draws
noise on CPU and runs on one MLU in BF16. Sequential offload moves each
layer to the card when needed.

```bash
bash tianyi/platforms/MLU_590/dcm_hunyuan/run.sh \
    --prompt 'a person swimming in ocean' --seed 42 --output /outputs/dcm.mp4
```

## Evaluation

```bash
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model dcm_hunyuan
```

[VBench](../../../../evaluation/vbench_t2v/README.md) generates 15 clips
with seeds 42–56. The CPU scorer averages 16 dimensions. Results are saved
under `outputs/dcm_hunyuan/vbench-t2v15-mlu590`.
