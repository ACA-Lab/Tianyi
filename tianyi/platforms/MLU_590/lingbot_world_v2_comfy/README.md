# LingBot World V2 14B Q6_K on MLU590

[LingBot World V2](https://github.com/RealRebelAI/Rebels_LingBot-World-V2_GGUF_ComfyUI/tree/f310acc1109e7af447d5c6efb94f29fe746408a1) animates a still image from a text prompt and a camera trajectory. The [A100 workflow](../../../models/lingbot_world_v2_comfy/workflow.json) moves forward and then holds position. It generates 21 frames at 16 fps with four sampling steps per chunk.

## Inference

The shared MLU590 image loads the Q6_K denoiser, Q4_K_S text encoder and Wan 2.1 VAE from [Hugging Face](https://huggingface.co/realrebelai/LingBot_World_V2_ComfyUI/tree/79be5d5f30d63327ac6020ced7f653cdbc301f49). The denoiser runs on one MLU590. Rotary embeddings, timestep embeddings and the flow conversion use the CPU for double precision.

Example input · [source.jpg](../../../models/lingbot_world_v2_comfy/source.jpg)

```sh
bash tianyi/platforms/MLU_590/lingbot_world_v2_comfy/run.sh \
  --image /workspace/tianyi/models/lingbot_world_v2_comfy/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/lingbot-v2.mp4
```

## Evaluation

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model lingbot_world_v2_comfy
```

[VBench I2V](../../../../evaluation/vbench_i2v/README.md) uses 15 image and prompt pairs with seeds 42–56. The final score averages ten dimensions. The fixed camera trajectory also applies to prompts that ask for a left pan.
