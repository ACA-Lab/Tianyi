# AnimateDiff Motion Adapter v1.5 on MetaX C500

[AnimateDiff v1.5](https://huggingface.co/guoyww/animatediff-motion-adapter-v1-5/tree/35dbf62fc976b40acaaf51192d24c1303cfe2dfb)
adds motion to [Realistic Vision V5.1](https://huggingface.co/SG161222/Realistic_Vision_V5.1_noVAE/tree/1e9f017a7b1eaefb63a1900ea6c5953d2739fd21).
The first run downloads both models and the
[MSE VAE](https://huggingface.co/stabilityai/sd-vae-ft-mse/tree/31f26fdeee1355a5c34592e401dd41e45d25a493)
from Hugging Face.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the assigned render node. The
[A100 sampler](../../../models/animatediff_motion_v15/infer.py) runs in FP16
with CPU offload, 16 Euler ancestral steps and guidance 7.5. It writes
16 frames at 384 × 384 and 10 fps.

```sh
bash tianyi/platforms/MUXI_C500/animatediff_motion_v15/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

## Evaluation

[VBench T2V](../../../../evaluation/vbench_t2v/README.md) uses 15 prompts with
seeds 42–56. The mean across 16 dimensions was **0.731354** on C500
and **0.728362** on A100.

```sh
python3 -m evaluation.vbench_t2v.evaluate_MUXIC500 --model animatediff_motion_v15
```
