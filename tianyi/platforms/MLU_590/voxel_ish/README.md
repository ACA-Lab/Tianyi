# Voxel-ish on MLU590

Voxel-ish is a Stable Diffusion fine-tune for illustrations built from visible voxels. The runner loads the published Diffusers components in FP16. It generates 512 × 512 images with 50 PNDM steps, guidance 7.5 and CPU-seeded noise. [Weights](https://huggingface.co/plasmo/voxel-ish/tree/844c9beac332b28842a3fac32a1e7971910ce8c4)

## Inference

Run from the repository root with the shared MLU590 image. The first run downloads the weights from Hugging Face. With the default output mount, this command writes `outputs/voxel_ish/sample.png`.

```sh
bash tianyi/platforms/MLU_590/voxel_ish/run.sh \
  --prompt 'a voxel-style train station in the mountains' --seed 42 --output /outputs/voxel_ish/sample.png
```

## Evaluation

GenEval runs 100 prompts and averages the single-object and two-object accuracies. The archived MLU590 run scored **0.63125**, with 77/80 and 6/20 correct. [GenEval protocol](../../../../evaluation/geneval/README.md)

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model voxel_ish
```

Images, detector results and `geneval_metrics.json` go to `outputs/voxel_ish/geneval100-mlu590/`.
