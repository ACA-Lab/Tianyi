# FLUX String Sandal LoRA on MetaX C500

The [String Sandal LoRA](https://huggingface.co/openfree/string-sandal)
adds thin-strapped sandals to FLUX.1-dev images. The BF16
pipeline uses 28 steps, guidance 3.5 and a 512-token limit at 1024 × 1024.

## Inference

Follow the [C500 setup](../README.md#setup). The launcher downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_string_sandal/run.sh \
  --prompt 'a pair of sandals on a beach, SS' --seed 42 --output /outputs/sandals.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#flux-string-sandal-on-c500)
appends ` SS` to the first 100 prompts and uses CPU seeds 42–141. The overall
score averages the single-object and two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_string_sandal
```
