# Golf Course Generator on Ascend 910B

Generate a 512 × 512 image with the [Hugging Face checkpoint](https://huggingface.co/bethecloud/golf-course-generator) and [A100 settings](../../../models/golf_course_generator/config.json).

```bash
bash tianyi/platforms/Ascend_910B/golf_course_generator/run.sh --prompt 'a photo of a bench' --seed 42 --output /outputs/golf_course_generator/bench.png
```

Run the first 100 [GenEval prompts](../../../../evaluation/geneval/) and score the images on CPU.

```bash
python3 -m evaluation.geneval.evaluate_ascend910b --model golf_course_generator
```
