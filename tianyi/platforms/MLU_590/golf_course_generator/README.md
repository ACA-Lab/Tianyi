# Golf Course Generator on MLU590

[Golf Course Generator](https://huggingface.co/bethecloud/golf-course-generator/tree/6912f223c75a5a6bf87b9d59824d986f51e226ab) is a Stable Diffusion checkpoint fine-tuned with DreamBooth on golf course photographs. The launcher downloads the pinned Diffusers components from Hugging Face. Both platform entries use FP16, 512 × 512 output, 25 PNDM steps and guidance 7.5.

## Inference

```sh
bash tianyi/platforms/MLU_590/golf_course_generator/run.sh --prompt 'a photo of a golf course in the hills' --seed 42 --output /outputs/golf-course.png
```

## Evaluation

```sh
python3 evaluation/geneval/evaluate_MLU590.py --model golf_course_generator
```

The MLU590 retest with matrix TF32 disabled scored 0.68750 on 100 GenEval prompts. The archived A100 score was 0.66875.
