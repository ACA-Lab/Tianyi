# Wan2.1-Fun V1.1 1.3B Control Camera on MLU590

[Wan2.1-Fun Control Camera](https://huggingface.co/alibaba-pai/Wan2.1-Fun-V1.1-1.3B-Control-Camera) follows a camera trajectory while generating video from a prompt. The example uses VideoX-Fun’s [left pan](https://github.com/aigc-apps/VideoX-Fun/blob/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515/asset/Pan_Left.txt) for all 81 frames at 832 × 480 and 16 fps.

## Inference

Prepare the [shared A100 tables](../chronoedit_14b/README.md#inference) once to reproduce the initial noise. The runner downloads the BF16 weights from Hugging Face. Both platforms use [50 steps, guidance 6 and TeaCache at 0.1](../../../models/wan21_fun_v11_1_3b_control_camera/config.json).

```sh
bash tianyi/platforms/MLU_590/wan21_fun_v11_1_3b_control_camera/run.sh \
  --prompt 'Fishing boats along a rocky coast' --seed 42 --output /outputs/pan.mp4
```

## Evaluation

[VBench](../../../../evaluation/vbench_t2v/README.md) uses the same camera path for 15 prompts with seeds 42–56. The mean over 16 dimensions was 0.673560 on MLU590 and 0.675308 on A100 with the same VideoX-Fun exporter.

```sh
python3 evaluation/vbench_t2v/evaluate_MLU590.py --model wan21_fun_v11_1_3b_control_camera
```
