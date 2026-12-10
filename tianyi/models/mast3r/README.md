# MASt3R

Estimate the rotation and translation direction from the first camera to the
second. The launcher downloads the author's metric checkpoint. On one A100,
MASt3R predicts both image orders at size 512. Reciprocal descriptor matches
and per-view focal estimates feed a local Essential Matrix RANSAC solver.
[Author code](https://github.com/naver/mast3r/tree/f5209afc300cec36239a7ac992263f36847bbba0) · [Checkpoint](https://huggingface.co/naver/MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric/tree/06e7259f34c3060f322df5cb0c7b9094f57e41fc) · [Checkpoint terms](https://github.com/naver/mast3r/blob/f5209afc300cec36239a7ac992263f36847bbba0/CHECKPOINTS_NOTICE)

Example inputs · [kitchen-00.jpg](kitchen-00.jpg) · [kitchen-08.jpg](kitchen-08.jpg)

```sh
bash tianyi/models/mast3r/run.sh --images /workspace/tianyi/models/mast3r/kitchen-00.jpg /workspace/tianyi/models/mast3r/kitchen-08.jpg \
    --output /outputs/pose.jsonl
python3 -m evaluation.mast3r_co3d.evaluate
```

The archived evaluation uses four view pairs per scene across ten CO3D test
scenes. It averages the histogram AUC at 30° equally across scenes. The run
scored **0.869167** with 40 valid pairs. This subset uses the local pose
solver and scores translation direction without resolving scale.
[CO3D test data](https://huggingface.co/datasets/Caesarrr/co3d_parquet/tree/387c4361b46213888fc97a48d97d77bdbe5373e9)
