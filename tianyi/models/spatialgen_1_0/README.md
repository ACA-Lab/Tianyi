# SpatialGen-1.0

```sh
tianyi/models/spatialgen_1_0/run.sh --scene /outputs/dataset/scene_00000 --seed 42
```

The scene directory follows the SpatialGen-Testset layout. One A100 runs the
image-to-scene pipeline and saves the color point cloud and rendered views.
The checkpoint downloads from [Hugging Face](https://huggingface.co/manycore-research/SpatialGen-1.0).

```sh
python3 evaluation/spatialgen_nvs/evaluate.py
```

The evaluation downloads `scenes.zip`, extracts `scene_00000` and scores its
15 paired RGB target views at 512 × 512. The archived mean PSNR was
**14.215257 dB** for this scene. [SpatialGen-Testset](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset)
