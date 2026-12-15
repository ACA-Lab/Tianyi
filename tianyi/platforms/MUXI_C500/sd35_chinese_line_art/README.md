# SD3.5 Chinese Line Art on MetaX C500

[SD3.5 Chinese Line Art](https://huggingface.co/Shakker-Labs/SD3.5-LoRA-Chinese-Line-Art) applies a line drawing LoRA to Stable Diffusion 3.5 Large. The pipeline uses BF16 weights and model CPU offload.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads [SD3.5 Large](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large) from ModelScope and the adapter from Hugging Face.

The [A100 configuration](../../../models/sd35_chinese_line_art/config.json) includes the negative prompt and uses 24 steps with guidance 4 at 768 × 768.

```sh
bash tianyi/platforms/MUXI_C500/sd35_chinese_line_art/run.sh \
  --prompt "a photo of a bench" --seed 42 --output /outputs/bench.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses 100 prompts with device seeds 42–141. The CPU detector scores each image and the final result averages the two category accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_chinese_line_art
```
