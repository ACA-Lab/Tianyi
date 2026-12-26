# LAMP Qwen2.5-VL

LAMP translates a text instruction into camera translation and rotation tags. This entry runs the motion planner in FP16 with the archived A100 sampling settings, including temperature 0.2 and a limit of 1024 new tokens. [Published checkpoint](https://huggingface.co/burakkizil/LAMP-Qwen-2.5-VL/tree/8427f761855a720eaa0b8a6abcc98f97f9dfe03c)

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the allocated card's render node. The launcher downloads the checkpoint from Hugging Face on first use.

```sh
bash tianyi/platforms/MUXI_C500/lamp_qwen25_vl/run.sh \
  --prompt 'Move the camera straight forward without rotating. Generate Camera Tags: ' \
  --seed 42 --output-dir /outputs/lamp
```

The output directory contains the model response and the parsed tags. The separate Motion21 evaluation uses the same 21 prompts and seeds as the A100 run. Both archived runs matched all four requested motion segments on 20 prompts. [Motion21 evaluation](../../../../evaluation/lamp_motion21/README.md)

```sh
python3 -m evaluation.lamp_motion21.evaluate_MUXIC500
```
