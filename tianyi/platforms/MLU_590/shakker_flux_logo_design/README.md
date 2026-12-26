# Shakker FLUX Logo Design on MLU590

[Logo Design](https://huggingface.co/Shakker-Labs/FLUX.1-dev-LoRA-Logo-Design/tree/3c09a22c71712dabcaaa8decadf73283419c4705) is a FLUX.1-dev LoRA that generates minimalist logos from short descriptions. The first run downloads [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev) from ModelScope and the adapter from Hugging Face.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images) and run from the repository root. The launcher fuses the adapter at scale 0.8 and prepends `wablogo, logo, Minimalist,` to each prompt.

```sh
bash tianyi/platforms/MLU_590/shakker_flux_logo_design/run.sh \
    --prompt 'a lemon with a leaf shaped like a sail' --seed 42 --output /outputs/logo_design.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md#mlu590) uses the first 100 prompts and CPU seeds 42–141. Both platforms use the [same settings](../../../models/shakker_flux_logo_design/config.json) for BF16 inference at 1024 × 1024 with 24 FlowMatch Euler steps and guidance 3.5.

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model shakker_flux_logo_design
```
