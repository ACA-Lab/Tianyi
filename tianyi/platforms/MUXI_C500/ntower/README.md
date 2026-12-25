# Namsan Tower on MetaX C500

[Namsan Tower](https://huggingface.co/seawolf2357/ntower/tree/286feaf49a72bb784f3c5889aa56439aff248474) is a LoRA for FLUX.1-dev that adds the Seoul landmark to a scene. The runner appends `namsan tower` to each prompt.

## Inference

Follow the [C500 setup](../README.md#setup). The first run downloads
[FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the adapter from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/ntower/run.sh \
  --prompt 'a traveler by a stone bridge' --seed 42 --output /outputs/traveler.png
```

The BF16 pipeline uses 20 FlowMatch Euler steps at 512 × 512, guidance 3.5,
a 256-token limit and a CPU generator.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) runs the first 100 prompts
with seeds 42–141 and scores the images on CPU.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model ntower
```
