# ControlNet 1.1 SD 1.5 Shuffle

The Shuffle annotator in controlnet-aux 0.0.10 rearranges the original COCO image using NumPy seed 42 plus its original subset index. The result is scaled to 512 × 512 with bilinear interpolation, then conditions SD 1.5 alongside the original caption. The model uses 20 UniPC steps, CFG 7 and the same seed for CUDA sampling. [ControlNet weights](https://huggingface.co/lllyasviel/control_v11e_sd15_shuffle/tree/8cf275970f984acf5cc0fdfa537db8be098936a3) · [Annotator package](https://pypi.org/project/controlnet-aux/0.0.10/)

Example input · [bench.jpg](bench.jpg)

```sh
bash tianyi/models/controlnet_sd15_shuffle_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_shuffle_coco25/bench.jpg \
  --prompt 'An oil painting of a park bench.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_shuffle_coco25
```

Run `M001166-shuffle25-20261128` scored 25 images on one A100. For each RGB channel, the evaluator normalizes a 32-bin intensity histogram and computes its Bhattacharyya coefficient against the shuffled image. The mean over channels and images was **0.9518238095**. This score measures agreement of the color distributions. [COCO condition evaluation](../../../evaluation/coco_control/README.md)
