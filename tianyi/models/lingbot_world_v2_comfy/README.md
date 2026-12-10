# LingBot World V2 14B Q6_K ComfyUI

The shared CUDA 12.4 image runs the RealRebelAI nodes on one A100 with the Q6_K denoiser, Q4_K_S UMT5 encoder and Wan 2.1 VAE, downloaded from the pinned Hugging Face snapshot. The workflow renders 21 frames at 16 fps with four causal sampling steps per chunk. [Weights](https://huggingface.co/realrebelai/LingBot_World_V2_ComfyUI/tree/79be5d5f30d63327ac6020ced7f653cdbc301f49) · [Author nodes and license](https://github.com/RealRebelAI/Rebels_LingBot-World-V2_GGUF_ComfyUI/blob/f310acc1109e7af447d5c6efb94f29fe746408a1/README.md#credits--license)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/lingbot_world_v2_comfy/run.sh \
  --image /workspace/tianyi/models/lingbot_world_v2_comfy/source.jpg --prompt "A brown bear in the water with a fish in its mouth." \
  --output /outputs/lingbot-v2.mp4
python3 -m evaluation.vbench_i2v.evaluate --model lingbot_world_v2_comfy
```

The archived VBench I2V run scored **0.8404229491788108** across ten dimensions and 15 inputs. The workflow uses the same forward-and-hold action for every prompt, including the left-pan cases. Interpret the camera-motion component in the context of that fixed trajectory. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)
