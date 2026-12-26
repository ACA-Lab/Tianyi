# Children's Simple Sketch for FLUX on MLU590

This LoRA turns a scene into a simple children's drawing. The launcher adds
the prefix `sketched style,` and merges the adapter into FLUX.1-dev on the
MLU at strength 1.5.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Children-Simple-Sketch/tree/e71e7326cd798e27d3db3453c29f7428fc0318f2)
from Hugging Face. Inference uses BF16 at 1024 × 1024 with 24 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/shakker_flux_children_simple_sketch/run.sh \
    --prompt 'a small sailboat on a lake' --seed 42 --output /outputs/shakker_flux_children_simple_sketch.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_children_simple_sketch
```
