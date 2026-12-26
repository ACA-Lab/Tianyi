# Hunyuan GameCraft 1.0 on MLU590

[Tencent’s GameCraft](https://huggingface.co/tencent/Hunyuan-GameCraft-1.0/tree/022caa8698ea7134cd7823875757e7322fe894d6) takes a scene image, a description and one camera action. It generates 33 frames at 1216 × 704 and 24 fps. The first-turn settings use 6 steps, guidance 2 and flow shift 5.

## Inference

Run from the repository root with the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590). The first run downloads the checkpoint from Hugging Face. The noise generator reads the [shared A100 tables](../../../../scripts/build_mlu590_sincos.py) in `HF_HOME/tianyi/a100-sincos`.

Example input · [start.jpg](../../../models/hunyuan_gamecraft/start.jpg)

```sh
bash tianyi/platforms/MLU_590/hunyuan_gamecraft/run.sh \
  --image /workspace/tianyi/models/hunyuan_gamecraft/start.jpg \
  --prompt 'A kitchen interior' \
  --action left --seed 42 --output /outputs/gamecraft.mp4
```

Use `W`, `A`, `S` or `D` to move and `left`, `right`, `up` or `down` to turn the camera by 30 degrees.

## Evaluation

```sh
python3 evaluation/wbench_navigation/evaluate_MLU590.py --model hunyuan_gamecraft
```

The [WBench subset](../../../../evaluation/wbench_navigation/fixtures.json) contains 15 first-person scenes. MegaSAM tracks the first action in each video. The mean navigation Accuracy and per-scene results are in `outputs/hunyuan_gamecraft/wbench-mlu590/metrics.json`.
