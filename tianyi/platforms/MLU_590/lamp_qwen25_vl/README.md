# LAMP Qwen2.5-VL on MLU590

[LAMP Qwen2.5-VL](https://huggingface.co/burakkizil/LAMP-Qwen-2.5-VL/tree/8427f761855a720eaa0b8a6abcc98f97f9dfe03c) turns a text description into a sequence of camera translations and rotations. The first run downloads the checkpoint from Hugging Face.

## Inference

Run from the repository root. The planner uses FP16, temperature 0.2 and a limit of 1,024 new tokens. At each step it samples from the MLU probabilities using the A100 Philox sequence.

```bash
bash tianyi/platforms/MLU_590/lamp_qwen25_vl/run.sh \
    --prompt 'Move the camera straight forward for the entire shot without any rotation. Generate Camera Tags: ' \
    --seed 42 --output-dir /outputs/lamp
```

`response.txt` contains the model response. `tags.txt` lists the six motion values for each segment.

## Evaluation

```bash
python3 evaluation/lamp_motion21/evaluate_MLU590.py --model lamp_qwen25_vl
```

[Motion21](../../../../evaluation/lamp_motion21) uses three prompts for each of seven camera motions. All four segments must match the expected translation and rotation. MLU590 and A100 both scored **20/21** (95.24%).
