# UNO on MetaX C500

[UNO](https://github.com/bytedance/UNO) uses a reference photo to guide
FLUX.1-dev as it draws the subject in a new scene. The C500 runner uses the
[A100 pipeline and sampling settings](../../../models/uno/config.json)
with the rank-512 adapter and CPU offload.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to your card's render node. The first run downloads the
[UNO adapter](https://huggingface.co/bytedance-research/UNO),
[T5](https://huggingface.co/google/t5-v1_1-xxl),
[CLIP](https://huggingface.co/openai/clip-vit-large-patch14) and
[FLUX.1-dev weights](https://modelscope.cn/models/AI-ModelScope/FLUX.1-dev).

Example input · [bench.jpg](../../../models/uno/bench.jpg)

```sh
bash tianyi/platforms/MUXI_C500/uno/run.sh \
  --image /workspace/tianyi/models/uno/bench.jpg \
  --prompt 'a photo of a bench' \
  --seed 42 --output /outputs/bench.png
```

UNO scales the long side of the reference to 512 pixels and generates a
512 × 512 image in 25 steps with guidance 4.

## Evaluation

[GenEval](../../../../evaluation/geneval/MUXI_C500.md#uno-on-c500) pairs the
first 100 prompts with COCO val2014 references. The overall score was
**0.73125** on C500 and **0.75625** on the paired A100 run.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model uno
```
