# Golf Course Generator on MetaX C500

[Golf Course Generator](https://huggingface.co/bethecloud/golf-course-generator)
generates golf course landscapes from text. The first run downloads the
Stable Diffusion pipeline from Hugging Face.

## Inference

Follow the [C500 setup](../README.md#setup) and run from the repository root.
The C500 launcher uses the A100 random stream and the same
[sampling settings](../../../models/golf_course_generator/config.json).
It runs in FP16 at 512 × 512 with 25 PNDM steps and guidance 7.5.

```bash
tianyi/platforms/MUXI_C500/golf_course_generator/run.sh \
  --prompt 'a photo of a bench' --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) scores one image per
prompt for the first 100 prompts, using seeds 42–141.

```bash
python3 -m evaluation.geneval.evaluate_MUXIC500 --model golf_course_generator
```
