# Live2Diff

M001082 translates video with a depth-conditioned streaming diffusion model. It uses the SD 1.5 base, the Live2Diff motion weights, MiDaS hybrid depth and the SD 1.5 LCM LoRA. The author pipeline runs four timesteps, warms up on eight frames and decodes with the full VAE. [Author code](https://github.com/open-mmlab/Live2Diff/tree/e40aa03a9a9d17f1232fd7a4566b3ee793e6893f) · [Motion checkpoint](https://huggingface.co/Leoxing/Live2Diff)

Example input · [road-motion.mp4](road-motion.mp4)

```sh
bash tianyi/models/live2diff/run.sh --video /workspace/tianyi/models/live2diff/road-motion.mp4 --prompt "watercolor illustration of a winding road through hills" --output /outputs/watercolor.gif
python3 evaluation/live2diff_edge/evaluate.py --model live2diff
```

One A100 produced 44 translated frames for the evaluation clip. Their mean edge F1 was **0.584498** against the matching processed input frames. [Evaluation](../../../evaluation/live2diff_edge)
