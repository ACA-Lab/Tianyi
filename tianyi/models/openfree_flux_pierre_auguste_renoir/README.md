# Pierre-Auguste Renoir for FLUX

This LoRA gives FLUX.1-dev images the brushwork and soft colors of Renoir's
paintings. The launcher adds the trigger word `Renoir` and uses an adapter
strength of 1.0.

## Inference

The launcher fetches FLUX.1-dev from ModelScope and the [LoRA](https://huggingface.co/openfree/pierre-auguste-renoir/tree/6ee541bec52ca5bf1bbbe00c962523fdf5c3182c)
from Hugging Face. It generates a 1024 × 1024 image in BF16 with 28 steps,
guidance 3.5 and a maximum text length of 512 tokens.

```bash
bash tianyi/models/openfree_flux_pierre_auguste_renoir/run.sh \
    --prompt 'a garden path lined with roses' --seed 42 --output /outputs/openfree_flux_pierre_auguste_renoir.png
```

## Evaluation

[GenEval](../../../evaluation/geneval) uses the first 100 prompts and seeds
42–141. The CPU generator supplies the initial noise for both platforms.

```bash
python3 evaluation/geneval/evaluate.py --model openfree_flux_pierre_auguste_renoir
```
