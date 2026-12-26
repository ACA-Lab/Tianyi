# ControlNet 1.1 SD 1.5 NormalBae

M001173 conditions SD 1.5 on estimated surface normals. The 25-image COCO run used FP16 on one A100, 512 × 512, **30** UniPC steps, CFG 7 and conditioning scale 1. [ControlNet weights](https://huggingface.co/lllyasviel/control_v11p_sd15_normalbae/tree/cb7296e6587a219068e9d65864e38729cd862aa8)

NormalBae runs on CPU with four threads and the frozen ScanNet checkpoint. Its source prediction preserves image aspect ratio before a Lanczos resize to the target. The scorer decodes the original and output estimates as normal vectors, averages their cosine over valid pixels, then averages across images. The formal run used the published `controlnet-aux==0.0.3` implementation. [Frozen annotator checkpoint](https://huggingface.co/lllyasviel/Annotators/blob/982e7edaec38759d914a963c48c4726685de7d96/scannet.pt) · [Annotator release](https://pypi.org/project/controlnet-aux/0.0.3/)

Example input · [mug-normals.png](mug-normals.png)

```sh
bash tianyi/models/controlnet_sd15_normalbae_coco25/run.sh \
  --image /workspace/tianyi/models/controlnet_sd15_normalbae_coco25/mug-normals.png \
  --prompt 'A blue ceramic mug.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 evaluation/coco_control/evaluate.py --model controlnet_sd15_normalbae_coco25
```

Run `M001173-normalbae-coco-val2014-25-20261128` yielded a mean surface-normal cosine similarity of **0.8956603670**.
