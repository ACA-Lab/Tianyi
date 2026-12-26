# SD3.5 Linear Red Light on MetaX C500

[Linear Red Light](https://huggingface.co/Shakker-Labs/SD3.5-LoRA-Linear-Red-Light)
adds red streaks of light to images from Stable Diffusion 3.5 Large.
C500 uses the [A100 configuration](../../../models/sd35_linear_red_light/config.json)
with BF16 weights, model CPU offload, 24 FlowMatch Euler steps and guidance
4.0. Each image is 768 × 768 pixels.

## Inference

Run from the repository root with the [shared C500 image](../whitebox_cartoonizer/README.md).
The first run downloads [SD3.5 Large](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-3.5-large)
from ModelScope and the LoRA from Hugging Face. Include `Linear red light`
in your prompt to activate the effect.

```sh
bash tianyi/platforms/MUXI_C500/sd35_linear_red_light/run.sh \
  --prompt 'a cat, Linear red light' --seed 42 --output /outputs/sd35_linear_red_light/cat.png
```

## Evaluation

[GenEval](../../../../evaluation/geneval/README.md) uses the first 100 prompts
unchanged and seeds 42 to 141, as on A100. The C500 generates one image
per prompt. The CPU evaluator averages the single-object and two-object
accuracies.

```sh
python3 -m evaluation.geneval.evaluate_MUXIC500 --model sd35_linear_red_light
```
