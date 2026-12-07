# FLUX String Sandal LoRA on MLU590

This LoRA adapts FLUX.1-dev to generate product photos of string sandals. Include `SS` in the prompt. The preset uses BF16, 1024 × 1024 images, 28 FlowMatch Euler steps and guidance 3.5. [Model card](https://huggingface.co/openfree/string-sandal/blob/520ee84da2e1a23081510c6ceeeb5adafaba8dfe/README.md)

## Inference

```sh
bash tianyi/platforms/MLU_590/openfree_flux_string_sandal/run.sh \
    --prompt 'A black string sandal on a studio backdrop SS' --seed 42 --output /outputs/sample.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model openfree_flux_string_sandal
```

The evaluator appends the trigger to the first 100 GenEval prompts. It uses seeds 42–141 and scores the images against the original labels.
