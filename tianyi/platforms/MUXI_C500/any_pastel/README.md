# AnyPastel on MetaX C500

[AnyPastel](https://huggingface.co/m4gnett/any-pastel/tree/2b99740da406d414a0e778d6f1c2b88b71b684f6)
generates pastel-style illustrations from text. The launcher downloads
`AnyPastel-nsfw-fp16.safetensors` from Hugging Face and the
[SD 1.5 configuration](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-v1-5/files?Revision=dc983240dd78d8251f6bbad75fd837e54006b3cc)
from ModelScope. It uses FP16, 50 DDIM steps, guidance 7.5 and 512 × 512 output.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500)
and set `MUXI_RENDER_DEVICE` to the assigned render node.

```sh
bash tianyi/platforms/MUXI_C500/any_pastel/run.sh \
  --prompt 'a photo of a bench' --seed 42 \
  --output /outputs/any_pastel/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
and CPU seeds 42–141. The overall score averages the single-object and
two-object accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model any_pastel
```
