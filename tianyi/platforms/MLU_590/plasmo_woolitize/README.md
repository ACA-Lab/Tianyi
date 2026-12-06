# Woolitize on MLU590

Woolitize renders objects as if they were made from soft fibers. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/plasmo/woolitize/tree/b756ad3874f6124a5be26ee721f99ae7423ebead)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/plasmo_woolitize/sample.png`.

```sh
bash tianyi/platforms/MLU_590/plasmo_woolitize/run.sh \
  --prompt 'a felt rabbit beside a spool of yellow thread' --seed 42 --output /outputs/plasmo_woolitize/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.61250**, with 74/80 and 6/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model plasmo_woolitize
```

Images, detector results and `geneval_metrics.json` go to `outputs/plasmo_woolitize/geneval100-mlu590/`.
