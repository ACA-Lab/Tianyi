# fofr SDXL Emoji on MetaX C500

[fofr SDXL Emoji](https://huggingface.co/fofr/sdxl-emoji/tree/d9adbc1e6d65aa36c5571da9340c53730a4f4eff)
turns a short subject description into an emoji. The runner downloads
[SDXL Base 1.0](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-xl-base-1.0)
from ModelScope and the LoRA and learned embeddings from Hugging Face.
It loads the LoRA at scale 0.8 and installs both tokens in both text encoders.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. Pass the subject alone.
The runner adds the `A <s0><s1> emoji of` prefix.

```sh
bash tianyi/platforms/MUXI_C500/fofr_sdxl_emoji/run.sh \
  --prompt 'a bench' --seed 42 --output /outputs/bench.png
```

The FP16 pipeline uses 50 Euler steps, guidance 7.5 and a CPU generator
for a 512 × 512 image.

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
with seeds 42–141. With both trigger tokens active, the category mean was
**0.625** on C500 and **0.65625** on A100. The earlier A100 score of 0.5125
used the default adapter scale without the two-token prefix.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fofr_sdxl_emoji
```
