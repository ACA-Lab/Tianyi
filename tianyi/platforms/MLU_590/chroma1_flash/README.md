# Chroma1 Flash on MLU590

Chroma1 Flash is a text-to-image model. The first MLU runs the transformer
and tiled VAE. The second runs the T5 text encoder. Both use FP16.
The adapter rounds T5 attention projections every 1,024 input channels
and uses the PyTorch 2.6 epsilon for the guidance layer's RMSNorm.

## Inference

Run from the repository root. The first run downloads the
[pinned checkpoint](https://huggingface.co/lodestones/Chroma1-Flash/tree/093c4f63b60507234aa53a073f1f9f565b3f4336)
from Hugging Face. The [A100 configuration](../../../models/chroma1_flash/config.json)
sets the image size to 512 × 512, FlowMatch Euler to 50 steps with shift 1,
and guidance to 7.5. Set `MLU_CARDS` to select two cards for either command.
The default is `0,1`.

```bash
bash tianyi/platforms/MLU_590/chroma1_flash/run.sh \
    --prompt 'a photo of a bench' --seed 42 --output /outputs/chroma1_flash/bench.png
```

## Evaluation

```bash
python3 evaluation/geneval/evaluate_MLU590.py --model chroma1_flash
```

[GenEval](../../../../evaluation/geneval/README.md) uses seeds 42–141 with a
CPU generator. The CPU scorer averages the single-object and two-object
accuracies. MLU590 scored **0.41250** and A100 **0.43125**.
