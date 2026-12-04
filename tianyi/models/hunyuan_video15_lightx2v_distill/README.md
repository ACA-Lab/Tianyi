# HunyuanVideo 1.5 LightX2V Distill

```sh
tianyi/models/hunyuan_video15_lightx2v_distill/run.sh \
  --prompt 'a person swimming in ocean' --seed 42 --output /outputs/swimmer.mp4
```

The A100 run used the 480p T2V BF16 checkpoint, four denoising steps and block CPU offload. It generated 81 frames at 848 × 480 and 16 fps. The base checkpoint supplies the ByT5 mapper. [LightX2V checkpoints](https://huggingface.co/lightx2v/Hy1.5-Distill-Models)

```sh
python3 evaluation/vbench_t2v/evaluate.py --model hunyuan_video15_lightx2v_distill
```

The archived 16-dimension VBench mean was **0.78206109874676**, using one video per prompt on the 15-prompt, 81-frame proxy. [Evaluation](../../../evaluation/vbench_t2v/README.md)
