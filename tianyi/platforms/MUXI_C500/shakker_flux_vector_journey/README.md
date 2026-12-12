# Shakker FLUX Vector Journey on MetaX C500

[Vector Journey](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Vector-Journey/tree/69d86c16cd87008cd1c4c15ba8a6307375672539)
is a FLUX.1-dev LoRA for drawing illustrated subjects against realistic
backgrounds. C500 uses the [A100 pipeline](../../../models/shakker_flux_vector_journey/)
and appends `artistic style blends reality and illustration elements.`
to each prompt.

## Inference

Set `MUXI_RENDER_DEVICE` to the allocated card's render node. The shared
`tianyi:muxic500` image downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the LoRA from Hugging Face. The FP16 pipeline uses
strength 1.0, 28 FlowMatch Euler steps, guidance 3.5 and a CPU generator
for each 1024 × 1024 image.

```sh
bash tianyi/platforms/MUXI_C500/shakker_flux_vector_journey/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/shakker_flux_vector_journey/bench.png
```

## Evaluation

Generate one image per prompt for the first 100
[GenEval prompts](../../../../evaluation/geneval/README.md) with seeds
42–141. The CPU evaluator scores the original prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model shakker_flux_vector_journey
```
