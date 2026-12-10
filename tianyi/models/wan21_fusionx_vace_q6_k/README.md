# Wan2.1 T2V 14B FusionX VACE Q6_K

Generate video from a subject reference image and a text prompt with the Q6_K GGUF checkpoint. The archived one-A100 workflow used WanVaceToVideo, eight UniPC steps with the simple schedule, shift 1, guidance scale 1 and VACE strength 1. It produced 49 frames at 832 × 480 and 16 fps. ComfyUI saved animated WebP at quality 95. The evaluation decoded each frame with Pillow and encoded H.264 at CRF 18. [Model release](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX_VACE-GGUF/tree/ed59e6d6299b5483b99bd4f2352b030f473ff09d) · [Workflow](workflow.json)

Example input · [bear.jpg](bear.jpg)

```sh
bash tianyi/models/wan21_fusionx_vace_q6_k/run.sh --image /workspace/tianyi/models/wan21_fusionx_vace_q6_k/bear.jpg --prompt 'a bear catching a fish' --seed 42 --output /outputs/sample.mp4
```

The task-specific proxy score was **0.8682993315265746** for `vbench_i2v_macro_mean_10_proxy_49f`, averaged over ten VBench-I2V dimensions. All 15 paired fixtures decoded. The original B2 contract called for 16 frames, and this workflow uses a 49-frame T2V-plus-VACE route. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)

```sh
python3 evaluation/vbench_i2v/evaluate.py --model wan21_fusionx_vace_q6_k
```
