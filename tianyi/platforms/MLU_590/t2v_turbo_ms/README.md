# T2V-Turbo MS on MLU590

[T2V-Turbo MS](https://github.com/Ji4chenLi/t2v-turbo/tree/eaae323f10d136796a33e8f5304ed50e40def570) uses a distilled LoRA to generate a video in four steps. The [A100 settings](../../../models/t2v_turbo_ms/config.json) give 16 frames at 256 × 256 and 8 fps with guidance 7.5.

## Inference

Prepare the [shared noise tables](../chronoedit_14b/README.md#inference) once. The first run downloads the [ModelScope 1.7B base](https://huggingface.co/ali-vilab/text-to-video-ms-1.7b) and the [LoRA](https://huggingface.co/jiachenli-ucsb/T2V-Turbo-MS). The loader merges the adapter in FP32 and runs the UNet in FP16.

```sh
bash tianyi/platforms/MLU_590/t2v_turbo_ms/run.sh \
    --prompt 'A river reflects the sunrise' --seed 42 --output /outputs/river.mp4
```

## Evaluation

Each of the 15 [VBench](../../../../evaluation/vbench_t2v/README.md) prompts starts in a fresh process. The author's loader initializes the time-conditioning projection before setting the sampling seed, so clips can vary between runs. The 16-dimension mean was **0.662582** on MLU590 and **0.674767** on A100.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model t2v_turbo_ms
```
