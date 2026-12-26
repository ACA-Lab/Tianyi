# vafipas663 Qwen-Edit-2509-Upscale-LoRA

The graph loads the Q4_K_M Qwen 2509 UNet, both publisher enhancement adapters and the eight-step FP32 Lightning V1.0 adapter at strength 1. Two bicubic branches scale the same original image to 0.3 and one megapixel. The run used eight LCM steps with the beta schedule, CFG 1, AuraFlow shift 0.08 and CPU-seeded noise. [Model](https://huggingface.co/vafipas663/Qwen-Edit-2509-Upscale-LoRA/tree/d3a3442e0418cb5bfe5c0e2d8b5ad4f7a1b8f117) · [Text encoder](https://huggingface.co/Comfy-Org/Qwen-Image_ComfyUI/tree/1f12b17be14c89b026c51a91d67c32f84bb047bc) · [VAE](https://huggingface.co/circlestone-labs/Anima/tree/f973fc41ec7545364ac9776c2440285f43ff2a30)

Example input · [bench-128.png](bench-128.png)

```sh
bash tianyi/models/qwen_edit_2509_upscale_lora/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2509_upscale_lora/bench-128.png \
  --prompt 'Sharpen the details of the wooden bench.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_2509_upscale_lora
```

Run `M002137-edit-02` scored 50 edits on one A100. The ImgEdit Judge mean was **4.01/5 (0.802)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
