# OmniConsistency

Example input · [castle.jpg](castle.jpg)

```sh
tianyi/models/omniconsistency/run.sh --image /workspace/tianyi/models/omniconsistency/castle.jpg \
  --prompt 'Paint the scene in oils with visible brushstrokes' \
  --seed 42 --output /outputs/painting.png
```

[OmniConsistency](https://huggingface.co/showlab/OmniConsistency) uses FLUX.1-dev with a spatial conditioning adapter and a fixed oil-painting LoRA. The archived run used one A100, BF16 and 20 steps at 512 × 512.

```sh
python3 evaluation/imgedit/evaluate.py --model omniconsistency
```

The fixed-adapter ImageEdit50 run averaged **2.34 / 5**, or **0.468**. The Judge recorded 13 score-order violations across the 50 samples. [Evaluation](../../../evaluation/imgedit/README.md)
