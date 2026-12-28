# FLUX String Sandal LoRA on Ascend 910B

The runner downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) and the [String Sandal LoRA](https://huggingface.co/openfree/string-sandal). Include `SS` in your prompt. GenEval appends it automatically.

```bash
tianyi/platforms/Ascend_910B/openfree_flux_string_sandal/run.sh \
    --prompt "A pair of black sandals on white linen SS" --seed 42 --output /outputs/sandals.png
python3 -m evaluation.geneval.evaluate_ascend910b --model openfree_flux_string_sandal
```
