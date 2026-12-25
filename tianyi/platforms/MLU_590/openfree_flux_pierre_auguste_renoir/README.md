# Pierre-Auguste Renoir for FLUX on MLU590

This LoRA gives FLUX.1-dev images the brushwork and soft colors of Renoir's
paintings. The launcher adds the trigger word `Renoir` and uses an adapter
strength of 1.0.

## Inference

From the repository root, use the [MLU590 image](../../../../dockerfiles/README.md).
The first run fetches [FLUX.1-dev](https://modelscope.cn/models/black-forest-labs/FLUX.1-dev)
from ModelScope and the [LoRA](https://huggingface.co/openfree/pierre-auguste-renoir/tree/6ee541bec52ca5bf1bbbe00c962523fdf5c3182c)
from Hugging Face. Inference uses BF16 at 1024 × 1024 with 28 FlowMatch Euler steps
and guidance 3.5.

```bash
bash tianyi/platforms/MLU_590/openfree_flux_pierre_auguste_renoir/run.sh \
    --prompt 'a garden path lined with roses' --seed 42 --output /outputs/openfree_flux_pierre_auguste_renoir.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts.
Both platforms draw initial noise on the CPU with seeds 42–141.
The detector allows TF32 for convolutions only, matching the A100 scorer.

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_pierre_auguste_renoir
```
