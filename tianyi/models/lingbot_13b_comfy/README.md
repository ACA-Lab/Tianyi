# LingBot 1.3B ComfyUI

The author lists image-conditioned generation as experimental for this T2V checkpoint. The shared CUDA 12.4 image runs the author's nodes in BF16 on one A100, with 41 frames at 832 × 480, 24 fps and 20 FlowUniPC steps. The launcher downloads the DiT, vision-language encoder and VAE from the pinned release. [Checkpoint](https://huggingface.co/realrebelai/LingBot_ComfyUI/tree/65ede0df6bf6f7800aa74622b5048c769298d966) · [Author nodes](https://github.com/RealRebelAI/ComfyUI_Rebels_LingBot/tree/731856c050fb097101030cf467b59f11d43ca015)

Example input · [source.jpg](source.jpg)

```bash
bash tianyi/models/lingbot_13b_comfy/run.sh \
  --image /workspace/tianyi/models/lingbot_13b_comfy/source.jpg --prompt "A brown bear in the water with a fish in its mouth." \
  --output /outputs/lingbot-13b.mp4
python3 -m evaluation.vbench_i2v.evaluate --model lingbot_13b_comfy
```

The archived 15-pair VBench I2V ten-dimension mean was **0.8575959945069023**. Some clips exhibited scene drift, blur or weak motion. [Evaluation protocol](../../../evaluation/vbench_i2v/README.md)
