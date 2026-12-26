# Vox2 on MLU590

Vox2 renders objects and scenes in a blocky voxel style. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/plasmo/vox2/tree/951a9c4a18dbb61728629bcd7e901e9ac5d0152d)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/vox2/sample.png`.

```sh
bash tianyi/platforms/MLU_590/vox2/run.sh \
  --prompt 'a voxel scene with a lighthouse and a red fishing boat' --seed 42 --output /outputs/vox2/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63750**, with 78/80 and 6/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model vox2
```

Images, detector results and `geneval_metrics.json` go to `outputs/vox2/geneval100-mlu590/`.
