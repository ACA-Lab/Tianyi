# VidToMe on Ascend 910B

VidToMe downloads [Stable Diffusion 1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5) and [CLIP ViT-L/14](https://huggingface.co/openai/clip-vit-large-patch14) from Hugging Face. Each edit uses 30 DDIM inversion steps and 30 generation steps.

```bash
tianyi/platforms/Ascend_910B/vidtome/run.sh --video /workspace/tianyi/models/vidtome/road-motion.mp4 \
  --source-prompt "A winding road through hills" \
  --edit-prompt "A winding road through hills, rendered as a detailed watercolor illustration" \
  --output-dir /outputs/watercolor
tianyi/platforms/Ascend_910B/vidtome/run.sh --evaluate
```

[Evaluation](../../../../evaluation/davis_vidtome/) downloads [DAVIS 2017](https://data.vision.ee.ethz.ch/csergi/share/davis/DAVIS-2017-trainval-480p.zip) and scores 15 clips with CLIP on CPU. Mean cosine similarity to the edit prompt was **0.283273**.
