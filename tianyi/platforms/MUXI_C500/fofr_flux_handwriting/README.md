# FLUX Handwriting on MetaX C500

[FLUX Handwriting](https://huggingface.co/fofr/flux-handwriting)
is a LoRA for [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
that draws handwritten text. Include `HWRIT handwriting` in your prompt
and put the text you want in quotes.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The first
run downloads the base model from ModelScope and the LoRA from Hugging Face.
The FP16 pipeline generates a 512 × 512 image in 20 steps at guidance 3.5.

```sh
docker build -f dockerfiles/Dockerfile_MUXIC500 -t tianyi:muxic500 dockerfiles
bash tianyi/platforms/MUXI_C500/fofr_flux_handwriting/run.sh \
  --prompt 'HWRIT handwriting saying "Hello" in blue ink on white paper' \
  --seed 42 --output /outputs/fofr_flux_handwriting/note.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 unmodified
prompts with seeds 42–141 and a 256-token limit. For an A100 comparison,
use the [same FP16 entry point](../../../../evaluation/geneval/README.md#flux-handwriting).
The original A100 launcher uses BF16 and CPU offload.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model fofr_flux_handwriting
```
