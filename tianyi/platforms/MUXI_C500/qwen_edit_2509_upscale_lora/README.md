# Qwen Edit 2509 Upscale LoRA on MetaX C500

This workflow restores fine details in a photo with two enhancement LoRAs and the eight-step Lightning adapter for Qwen Image Edit 2509.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500).
Set `MUXI_RENDER_DEVICE` to the allocated render node.
Place a source photo in `outputs/input.jpg`. The first run downloads the weights from Hugging Face.

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_2509_upscale_lora/run.sh \
  --image /outputs/input.jpg --prompt 'Restore fine detail in the brickwork and window frames.' \
  --seed 42 --output /outputs/result.png
```

ComfyUI loads the Q4_K_M model and applies each adapter at strength 1.0. The sampler uses eight LCM steps with the beta schedule, CFG 1.0 and a shift of 0.08.

## Evaluation

[ImgEdit](../../../../evaluation/imgedit/README.md) runs the same workflow on 50 source images and scores the edits against their instructions.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_2509_upscale_lora
```
