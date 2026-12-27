# Singularity LTX-2.3 OmniCine V1 on Ascend 910B

Generate 33 frames at 512 × 896 and 24 fps. The first run downloads the [OmniCine LoRA](https://huggingface.co/WarmBloodAban/Singularity-LTX-2.3_OmniCine_V1), [LTX-2.3 distilled checkpoint](https://huggingface.co/Lightricks/LTX-2.3) and [text encoder](https://huggingface.co/Comfy-Org/ltx-2).

```bash
tianyi/platforms/Ascend_910B/singularity_ltx23_omnicine/run.sh \
    --image /workspace/tianyi/models/singularity_ltx23_omnicine/bear.jpg \
    --prompt 'a bear in the water' --seed 42 --output /outputs/bear.mp4
```

Score 15 [VBench image and prompt pairs](../../../../evaluation/vbench_i2v/) across 10 dimensions on CPU.

```bash
python3 -m evaluation.vbench_i2v.evaluate_ascend910b --model singularity_ltx23_omnicine
```
