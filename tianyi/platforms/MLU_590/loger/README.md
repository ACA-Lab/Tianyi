# LoGeR on MLU590

LoGeR reconstructs scene geometry from successive RGB frames. It uses
test-time updates and sliding-window attention. The launcher downloads the
original checkpoint from Hugging Face and writes point maps, confidence and
camera poses to an NPZ file. [Checkpoint](https://huggingface.co/Junyi42/LoGeR/tree/a216ea49123e05cc3281a6237aef7d4bc4ca7550) · [Author source](https://github.com/Junyi42/LoGeR/tree/7685b7a41949e62ed8a69309642465aee4cb89ba)

## Inference

Pass the frames in order. The MLU590 entry uses the same window, overlap and
BF16 autocast settings as the A100 preset.

Example inputs · [kitchen-00.jpg](../../../models/loger/kitchen-00.jpg) · [kitchen-08.jpg](../../../models/loger/kitchen-08.jpg)

```sh
bash tianyi/platforms/MLU_590/loger/run.sh \
  --images /workspace/tianyi/models/loger/kitchen-00.jpg \
           /workspace/tianyi/models/loger/kitchen-08.jpg \
  --output /outputs/geometry.npz
```

## Evaluation

```sh
python3 evaluation/seven_scenes_depth/evaluate_MLU590.py --model loger
```

The evaluator downloads the 7-Scenes Chess sequence and uses frames 0 and 10
of sequence 03. It compares the depth from each local point map with the
Kinect depth after median-scale alignment. [Evaluation](../../../../evaluation/seven_scenes_depth/README.md)
