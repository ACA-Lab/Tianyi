# FLUX President K-DJ LoRA on MetaX C500

President K-DJ is a portrait LoRA for FLUX.1-dev. Both platforms use BF16 with model CPU offload, 20 Flow Match Euler steps, guidance 3.5 and a 256-token limit at 512 × 512. [FLUX.1-dev base](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) · [President K-DJ adapter](https://huggingface.co/openfree/president-k-dj/tree/b36681f9579a91b539e9e7b4ab30bd48147d2181)

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. On first use, the launcher downloads the base model and adapter.

```sh
bash tianyi/platforms/MUXI_C500/openfree_flux_president_k_dj/run.sh \
  --prompt 'A studio portrait of an elderly man in a dark suit' --seed 42 --output /outputs/openfree_flux_president_k_dj/portrait.png
```

The archived [GenEval evaluation](../../../../evaluation/geneval/README.md) scored 0.86875 on C500 and 0.84375 on A100 on the same 100 prompts.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model openfree_flux_president_k_dj
```
