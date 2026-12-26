# Wan2.2 Fun A14B Control Q6_K on MLU590

Wan2.2 Fun Control uses a driving video, a reference image and a caption to generate a new clip. The shared MLU590 image downloads the high- and low-noise Q6_K experts from Hugging Face. The ComfyUI graph runs six UniPC steps per expert. [Checkpoint](https://huggingface.co/QuantStack/Wan2.2-Fun-A14B-Control-GGUF/tree/26d412a4bec09e1324fc80654dcee0d58218db52) · [Workflow](../../../models/wan22_fun_a14b_control_q6_k/workflow.json)

## Inference

The scored configuration generates 33 frames at 480 × 832 and 16 fps. Self-attention processes RoPE in token tiles and uses the MLU fused kernel with contiguous queries and keys.

Example inputs · [full-person.jpg](../../../models/wan22_fun_a14b_control_q6_k/full-person.jpg) · [dancer-pose.mp4](../../../models/wan22_fun_a14b_control_q6_k/dancer-pose.mp4)

```sh
bash tianyi/platforms/MLU_590/wan22_fun_a14b_control_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_fun_a14b_control_q6_k/full-person.jpg \
  --control /workspace/tianyi/models/wan22_fun_a14b_control_q6_k/dancer-pose.mp4 \
  --prompt 'An astronaut raises both arms' \
  --seed 42 --output /outputs/dancer.mp4
```

## Evaluation

The evaluator recreates the 15 fixed X-Dance excerpts and scores the generated clips with the VBench I2V DINO subject judge. The archived MLU590 mean was **0.953442**. [X-Dance protocol](../../../../evaluation/xdance_video_control/README.md)

```sh
python3 evaluation/xdance_video_control/evaluate_MLU590.py --model wan22_fun_a14b_control_q6_k
```
