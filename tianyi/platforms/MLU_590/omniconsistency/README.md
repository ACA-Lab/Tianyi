# OmniConsistency on MLU590

OmniConsistency uses an image-conditioning adapter on FLUX.1-dev. This entry applies the fixed oil-painting LoRA from the benchmark. The FLUX.1-dev base downloads from ModelScope, and the adapters download from Hugging Face. The source keeps its original RGB size. The BF16 pipeline runs 20 steps at guidance 3.5 and produces a 512 × 512 output.

## Inference

Example input · [castle.jpg](../../../models/omniconsistency/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/omniconsistency/run.sh \
  --image /workspace/tianyi/models/omniconsistency/castle.jpg \
  --prompt 'Paint the scene in oils with visible brushstrokes' \
  --seed 42 --output /outputs/painting.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model omniconsistency
```

The evaluator downloads the 50 ImgEdit fixtures and runs the same oil-painting adapter on every source. The archived normalized scores were 0.462 on MLU590 and 0.468 on A100. Results are saved under `outputs/omniconsistency/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
