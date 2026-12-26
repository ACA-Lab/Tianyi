# FLUX Dev Panorama LoRA 2 on MetaX C500

[Panorama LoRA 2](https://huggingface.co/jbilcke-hf/flux-dev-panorama-lora-2)
adapts FLUX.1-dev to generate panoramic views. The launcher downloads the
adapter from Hugging Face and [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope.

## Inference

Use the [shared C500 image](../whitebox_cartoonizer/README.md) and set
`MUXI_RENDER_DEVICE` to your card's render node. Run from the repository root.

```sh
bash tianyi/platforms/MUXI_C500/flux_dev_panorama_2/run.sh \
  --prompt 'HDRI panoramic view of TOK, a lake surrounded by mountains' \
  --seed 42 --output /outputs/flux_dev_panorama_2/lake.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
without adding the panorama trigger. The [A100 settings](../../../models/flux_dev_panorama_2/config.json)
generate one 512 × 512 image per prompt in FP16 with 50 steps, guidance 7.5
and CPU seeds 42–141. Both platforms leave the negative prompt unset.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model flux_dev_panorama_2
```
