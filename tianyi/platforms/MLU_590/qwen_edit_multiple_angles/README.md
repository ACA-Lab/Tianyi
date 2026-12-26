# Qwen Edit 2509 Multiple Angles on MLU590

The Multiple Angles LoRA changes the viewpoint of a reference image. The same Qwen Image Edit 2509 base and two adapters run on both platforms, with the camera-angle and Lightning V1.1 adapters at weight 1. The input fits within 896 × 512 with its aspect ratio preserved. The pipeline renders at 896 × 512 in eight steps, with true CFG 1 and a CPU generator. [Weights and A100 settings](../../../models/qwen_edit_multiple_angles/README.md)

Example input · [mug.png](../../../models/qwen_edit_multiple_angles/mug.png)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_multiple_angles/run.sh \
  --image /workspace/tianyi/models/qwen_edit_multiple_angles/mug.png \
  --prompt 'Place the mug on a wooden table near a window.' \
  --seed 42 --output /outputs/edited.png
```

The evaluation uses the fixed 50 ImgEdit fixtures and the slow Judge processor. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_multiple_angles
```
