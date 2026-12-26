# CandyPunk on MetaX C500

[CandyPunk](https://huggingface.co/Conflictx/CandyPunk/tree/591e3be7dc44b93f92ac228d8dd1197bd319a74f)
is a textual inversion embedding for
[Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1).
The [A100 configuration](../../../models/candy_punk/config.json) uses FP16,
four DDIM steps and guidance 7.5 at 512 × 512. C500 applies an explicit CLIP
causal mask and keeps selected UNet convolution outputs contiguous in NCHW order.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and
set `MUXI_RENDER_DEVICE` to the assigned render node. The launcher downloads
the base model and embedding. Use `CandyPunk` in the prompt to apply the style.

```sh
bash tianyi/platforms/MUXI_C500/candy_punk/run.sh \
  --prompt 'a CandyPunk gingerbread house in a forest' \
  --seed 42 --output /outputs/house.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 official
prompts and seeds 42–141. These prompts omit the trigger word, so the score
measures object generation with the style inactive.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model candy_punk
```
