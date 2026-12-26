# Qwen Edit 2509 Upscale LoRA on MetaX C500

This workflow restores fine details in a photo with two enhancement LoRAs and the eight-step Lightning adapter for Qwen Image Edit 2509.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
The first run downloads the
[Q4_K_M base model](https://huggingface.co/unsloth/Qwen-Image-Edit-2509-GGUF/blob/48752c5393a687d8db127a0a31367c54b8104296/qwen-image-edit-2509-Q4_K_M.gguf),
[two enhancement LoRAs](https://huggingface.co/vafipas663/Qwen-Edit-2509-Upscale-LoRA/tree/d3a3442e0418cb5bfe5c0e2d8b5ad4f7a1b8f117)
and [eight-step Lightning LoRA](https://huggingface.co/lightx2v/Qwen-Image-Lightning/blob/e74da8d4e71a54b341de86aa9f8d2509165aa513/Qwen-Image-Edit-2509/Qwen-Image-Edit-2509-Lightning-8steps-V1.0-fp32.safetensors).
The [model configuration](../../../models/qwen_edit_2509_upscale_lora/config.json)
also lists the text encoder and VAE.

Example input · [bench-128.png](../../../models/qwen_edit_2509_upscale_lora/bench-128.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2509_upscale_lora/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_upscale_lora/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/result.png
```

ComfyUI loads the Q4_K_M model and applies each adapter at strength 1.0. The sampler uses eight LCM steps with the beta schedule, CFG 1.0 and a shift of 0.08.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs the same workflow on 50 source images and scores the edits against their instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_upscale_lora
```
