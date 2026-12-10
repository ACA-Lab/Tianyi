# Wan2.2 Fun A14B Control Q6_K

This model takes a driving video, a reference image and a caption. The scored ComfyUI graph loads QuantStack's high- and low-noise Q6_K experts, Wan's FP16 UMT5 encoder and the Wan2.1 VAE. Each clip ran on one A100. The archived batch split the 15 clips between two independent workers. [QuantStack checkpoint](https://huggingface.co/QuantStack/Wan2.2-Fun-A14B-Control-GGUF/tree/26d412a4bec09e1324fc80654dcee0d58218db52) · [Workflow](workflow.json)

Example inputs · [full-person.jpg](full-person.jpg) · [dancer-pose.mp4](dancer-pose.mp4)

```sh
bash tianyi/models/wan22_fun_a14b_control_q6_k/run.sh \
  --image /workspace/tianyi/models/wan22_fun_a14b_control_q6_k/full-person.jpg --control /workspace/tianyi/models/wan22_fun_a14b_control_q6_k/dancer-pose.mp4 \
  --prompt 'An astronaut raises both arms' --seed 42 --output /outputs/dancer.mp4
```

The X-Dance control-video run used 33 frames at 480 × 832 and 16 fps. It split 12 UniPC steps evenly between the high- and low-noise experts, with a simple schedule, shift 3 and CFG 3.5. The 15-clip VBench-I2V DINO subject proxy scored **0.9497075366352996**. It measures preservation of the reference appearance and consistency between consecutive generated frames. [Protocol](../../../evaluation/xdance_video_control/README.md)

```sh
python3 evaluation/xdance_video_control/evaluate.py --model wan22_fun_a14b_control_q6_k
```
