# Wan2.1 T2V FusionX Q6_K on MetaX C500

[Wan2.1 T2V FusionX Q6_K](https://huggingface.co/QuantStack/Wan2.1_T2V_14B_FusionX-GGUF) (M001644) generates 81-frame videos from text at 1024 × 576 and 16 fps. The C500 launcher loads the [A100 workflow](../../../models/wan21_t2v_fusionx_q6_k/workflow.json) in ComfyUI with the GGUF nodes. It uses FP32 noise on CPU and eight FP16 UniPC steps with guidance 1 and shift 1.

## Inference

Build the [shared C500 image](../../../../dockerfiles/Dockerfile_MUXIC500) and set `MUXI_RENDER_DEVICE` to the assigned render node. The first run downloads the Q6_K model and the [Wan text encoder and VAE](https://huggingface.co/Comfy-Org/Wan-2.1) from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/wan21_t2v_fusionx_q6_k/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimming.mp4
```

## Evaluation

The [VBench evaluator](../../../../evaluation/vbench_t2v/README.md) runs 15 prompts with seeds 42–56. Both platforms decode the animated WebP output to RGB and encode it as H.264 before scoring.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model wan21_t2v_fusionx_q6_k
```
