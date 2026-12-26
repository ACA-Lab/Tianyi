# ZenCtrl on MLU590

[ZenCtrl](https://github.com/FotographerAI/ZenCtrl) places a reference object in a
scene described by a prompt. It crops the input to a square, fills transparent
areas with white and encodes the object twice. FLUX.1-schnell generates a
1024 × 1024 image in eight BF16 steps.

## Inference

The launcher downloads the [subject adapter](https://huggingface.co/fotographerai/zenctrl_tools)
from Hugging Face and the [base files](base.json) from ModelScope.

Use the shared noise tables in `$HF_HOME/tianyi/a100-sincos`. For a new cache,
run `python3 -m scripts.build_mlu590_sincos` once on an A100 with CUDA 12.4
and copy that directory to the same location on the MLU host.

Example input · [mug.png](../../../models/zenctrl/mug.png)

```bash
bash tianyi/platforms/MLU_590/zenctrl/run.sh \
  --image /workspace/tianyi/models/zenctrl/mug.png \
  --prompt 'A studio photograph of this object on a white background' \
  --seed 42 --output /outputs/zenctrl.png
```

## Evaluation

```bash
python3 evaluation/zenctrl_gso30/evaluate_MLU590.py --model zenctrl
```

The evaluator downloads the [GSO-30 views](../../../../evaluation/ominicontrol_gso30)
and generates one image per object with seeds 42–71. DINOv2-large compares
each result with 15 views of each object on CPU. Top-1 accuracy counts how
often the closest match belongs to the reference object.
