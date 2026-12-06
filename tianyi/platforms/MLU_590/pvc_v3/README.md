# PVC v3 on MLU590

PVC v3 generates images in the style of photographed PVC figurines. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/p1atdev/pvc-v3/tree/1222cea362bfa36297519969d9b0fcf88ef1c9f6)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/pvc_v3/sample.png`.

```sh
bash tianyi/platforms/MLU_590/pvc_v3/run.sh \
  --prompt 'a PVC figurine of an astronaut on a display shelf' --seed 42 --output /outputs/pvc_v3/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.75625**, with 77/80 and 11/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model pvc_v3
```

Images, detector results and `geneval_metrics.json` go to `outputs/pvc_v3/geneval100-mlu590/`.
