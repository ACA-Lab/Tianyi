# FreeSplatter-S

FreeSplatter-S estimates the camera-to-world poses and focal lengths of two images using the scene checkpoint and the author's focal estimation and PnP. The A100 evaluation uses 512 × 512 center crops and 10 PnP iterations. [Author source and license](https://github.com/TencentARC/FreeSplatter/tree/70ef1ff0a8b618d80aab6eaad3cc580536da2ece) · [Model weights](https://huggingface.co/TencentARC/FreeSplatter/tree/728fad7e13bad72d7a47407be523fdb571832e08)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```bash
bash tianyi/models/freesplatter_scene/run.sh --images /workspace/tianyi/models/freesplatter_scene/kitchen-00.jpg /workspace/tianyi/models/freesplatter_scene/kitchen-08.jpg \
    --output /outputs/poses.npz
python3 evaluation/co3d_freesplatter/evaluate.py --model freesplatter_scene
```

The archived pose AUC@20 is **0.6429871097224216**. The evaluation uses slots 0 and 4 in each of the first ten frozen CO3D scenes. [CO3D data export](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)
