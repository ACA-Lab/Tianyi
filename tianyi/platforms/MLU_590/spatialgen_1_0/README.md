# SpatialGen-1.0 on MLU590

[SpatialGen](https://huggingface.co/manycore-research/SpatialGen-1.0) predicts new views and a colored point cloud from an indoor scene. The MLU590 runner projects the points with PyTorch and runs both denoising rounds in FP16.

## Inference

Use the [shared image](../../../../dockerfiles/Dockerfile_MLU590) with Cambricon xFormers `0.0.30+mlu0.12.0.pt2.9`. To match the A100 random stream, run `python3 -m scripts.build_mlu590_sincos` once on an A100 and copy `$HF_HOME/tianyi/a100-sincos` to the same cache location on the MLU host.

Place a [SpatialGen-Testset](https://huggingface.co/datasets/manycore-research/SpatialGen-Testset) scene in `outputs/dataset/`. The first run downloads the checkpoint from Hugging Face.

```sh
bash tianyi/platforms/MLU_590/spatialgen_1_0/run.sh --scene /outputs/dataset/scene_00000 --seed 42
```

## Evaluation

The evaluation downloads `scene_00000` from the test set and uses one input view. Each of the two rounds runs eight steps at guidance 3.5. The score is the mean PSNR of 15 target views at 512 × 512, saved in `outputs/spatialgen-mlu590/nvs/metrics.json`.

```sh
python3 evaluation/spatialgen_nvs/evaluate_MLU590.py --model spatialgen_1_0
```
