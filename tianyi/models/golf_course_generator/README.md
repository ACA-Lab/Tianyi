# Golf Course Generator

Generate a single image on an A100.

```sh
bash tianyi/models/golf_course_generator/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/golf_course_generator/bench.png
```

The archived run loaded the published Diffusers components, including the bundled VAE, in FP16. It used the PNDM scheduler, 25 steps, guidance scale 7.5 and a CUDA generator for 512 × 512 images. [Published model](https://huggingface.co/bethecloud/golf-course-generator/tree/6912f223c75a5a6bf87b9d59824d986f51e226ab) · [Inference settings](config.json)

Run all 100 GenEval prompts and score the outputs.

```sh
python3 evaluation/geneval/evaluate.py --model golf_course_generator
```

The archived results give 79/80 correct single-object prompts and 7/20 correct two-object prompts. The mean of the two category accuracies is **0.66875**. [GenEval protocol](../../../evaluation/geneval/README.md)
