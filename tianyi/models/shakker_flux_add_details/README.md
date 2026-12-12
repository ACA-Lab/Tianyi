# Shakker FLUX Add Details

[Add Details](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-add-details/tree/dcc62e412091c3dd58533613f6e3801a77817680) is a FLUX.1-dev LoRA for enhancing texture and skin detail in photographs. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face. No trigger word is needed.

## Inference

The [author's settings](config.json) fuse the LoRA at scale 1.0. One A100 runs the BF16 pipeline at 768 × 1024 with 24 FlowMatch Euler steps and guidance 3.5.

```sh
bash tianyi/models/shakker_flux_add_details/run.sh \
    --prompt 'a portrait of a ceramic artist at her workbench' --seed 42 --output /outputs/add_details.png
```

## Evaluation

[GenEval](../../../evaluation/geneval/README.md) generates one image for each of the first 100 prompts using CPU seeds 42–141. It averages the single-object and two-object accuracies.

```sh
python3 evaluation/geneval/evaluate.py --model shakker_flux_add_details
```
