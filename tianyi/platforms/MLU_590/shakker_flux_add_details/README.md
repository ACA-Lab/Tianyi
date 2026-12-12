# Shakker FLUX Add Details on MLU590

[Add Details](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-add-details/tree/dcc62e412091c3dd58533613f6e3801a77817680) is a FLUX.1-dev LoRA for enhancing texture and skin detail in photographs. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face. No trigger word is needed.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) first. Both platforms use the [same settings](../../../models/shakker_flux_add_details/config.json). A single MLU590 runs the BF16 pipeline with the LoRA fused at scale 1.0, generating a 768 × 1024 image in 24 FlowMatch Euler steps with guidance 3.5.

```sh
bash tianyi/platforms/MLU_590/shakker_flux_add_details/run.sh \
    --prompt 'a portrait of a ceramic artist at her workbench' --seed 42 --output /outputs/add_details.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and CPU seeds 42–141. It averages the single-object and two-object accuracies and writes the results to `outputs/shakker_flux_add_details/geneval100-mlu590/`.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_add_details
```
