# Wan2.1-Fun-14B-InP

Generate a 49-frame clip at 640 × 384 and 16 fps from one image and its text prompt. The archived one-A100 run used BF16, model CPU offload, FlashAttention 2, TeaCache and 50 flow-matching steps with guidance scale 6. The first frame supplies both the inpainting condition and the CLIP image. [Model release](https://huggingface.co/alibaba-pai/Wan2.1-Fun-14B-InP/tree/480a40ea72dd5fb2db5e26794902198f1e4be908) · [VideoX-Fun source](https://github.com/aigc-apps/VideoX-Fun/tree/67e3b4b8184ae8ff61ab3e3fbdb68bb817f41515)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_fun_14b_inp/run.sh --image /workspace/tianyi/models/wan21_fun_14b_inp/bear.jpg --prompt 'a bear catching a fish' --seed 42 --output /outputs/sample.mp4
```

The archived task-specific proxy scored **0.8079146373225102** for `vbench_i2v_macro_mean_10_proxy_49f_384x640_15fixtures`. It averages ten VBench-I2V dimensions over 15 frozen image/prompt pairs and seeds 42–56. All 15 outputs decoded. The clip length and resolution were reduced from the author’s 81 frames at 832 × 480 for the 40 GB card. The original tracker retained its B1 label, whose text-to-video protocol uses different inputs and dimensions. [Paired fixtures and evaluator](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_fun_14b_inp
```
