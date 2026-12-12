# FLUX Coloring Book on MetaX C500

[Coloring Book](https://huggingface.co/prithivMLmods/Coloring-Book-Flux-LoRA)
is a LoRA for drawing black outlines on a white background. The runner downloads
the adapter from Hugging Face and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope. It uses BF16 with CPU offload.

## Draw a coloring page

Use the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to your allocated render node. From the repository
root, run the following command.

```sh
bash tianyi/platforms/MUXI_C500/prithiv_flux_coloring_book/run.sh \
  --prompt 'Coloring Book, a sailboat on a lake' \
  --seed 42 --output /outputs/sailboat.png
```

## Evaluate on GenEval

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model prithiv_flux_coloring_book
```

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged and seeds 42–141. The runner uses the author's recommended
1024 × 1024 resolution, 20 steps, guidance 3.5 and a 256-token T5 limit.
