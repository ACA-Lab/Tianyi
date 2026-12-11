# HY-Motion SSAE

The evaluation selects 100 prompts from Tencent’s six SSAE categories using the published questions and sampling seed 20261118. The sample contains 17 daily, 20 fitness, 17 game, 17 locomotion, 15 social and 14 sports prompts. Each prompt produces a four-second motion at 30 fps with seed 42. [SSAE dataset](https://github.com/Tencent-Hunyuan/HY-Motion-1.0/tree/c71ea6c694d8f221c742ff435d9447fa88f91707/ssae/ssae_prompts)

The official wooden-mesh viewer renders native frames 0, 8, …, 112 and 119 from the front at 320 × 320. A pinned Qwen2.5-VL-3B-Instruct judges the resulting 4 fps videos using the author’s SSAE question template and greedy decoding. The runner keeps each response and normalized answer. The A100 run recorded **237 Yes answers out of 324**, giving **0.7314814815**. [Judge weights](https://modelscope.cn/models/Qwen/Qwen2.5-VL-3B-Instruct)

## MetaX C500

The [C500 launcher](../../tianyi/platforms/MUXI_C500/hy_motion_1_0/README.md)
uses the same 100 prompts and seed 42. The evaluation runs generation
and judging in separate containers and saves the rendered clips,
normalized answers and score.

With both platforms’ archived motions rendered and judged in the same
environment, C500 answered **236/324** and A100 answered **235/324**.
The relative difference was **0.43%**.

```sh
python3 -m evaluation.hy_motion_ssae.evaluate_MUXIC500
```
