# SANA-WM Bidirectional on MLU590

SANA-WM turns an image and text prompt into a short video along the author's fixed camera path. The first stage uses 60 steps at 1280 × 704. The LTX-2 refiner writes eight frames at 16 fps. Both platforms use the same weights and camera files. On MLU590 the refiner converts the FP8-rounded weights to BF16 before transferring them to the card. [Author code and camera files](https://github.com/NVlabs/Sana/tree/f9178744c096dcf2a2ea773da183e341bcbeb044) · [Checkpoint](https://huggingface.co/Efficient-Large-Model/SANA-WM_bidirectional/tree/e96271d77398def8ebb9fc595e7c0056dc625ab7)

## Inference

Example input · [source.jpg](../../../models/sana_wm/source.jpg)

```sh
bash tianyi/platforms/MLU_590/sana_wm/run.sh \
  --image /workspace/tianyi/models/sana_wm/source.jpg \
  --prompt 'A brown bear in the water with a fish in its mouth.' \
  --seed 42 --output /outputs/sana-wm.mp4
```

## Evaluation

The shared VBench I2V evaluator downloads the official images, generates 15 clips on MLU590 and scores them on the CPU. The archived ten-dimension mean was 0.725653 on MLU590 and 0.726766 on A100.

```sh
python3 evaluation/vbench_i2v/evaluate_MLU590.py --model sana_wm
```
