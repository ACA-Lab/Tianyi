# YOSO StableDelight on MetaX C500

YOSO StableDelight removes lighting from an RGB image to estimate its diffuse color. It runs the original predictor in FP16 at processing resolution 2048, with the same settings as A100. The first run downloads the pinned checkpoint. [StableDelight](https://github.com/Stable-X/StableDelight/tree/b94737cf03ac03763e9bf95f415a82b3ba3f452d) · [Checkpoint](https://huggingface.co/Stable-X/yoso-delight-v0-4-base/tree/a06a968fbc59830ad36f2a7256d191bd0c20d3ce)

## Inference

Build the shared image and set `MUXI_RENDER_DEVICE` to the allocated C500 render node. [C500 setup](../whitebox_cartoonizer/README.md)

Example input · [warm-studio.jpg](../../../models/yoso_delight/warm-studio.jpg)

```sh
bash tianyi/platforms/MUXI_C500/yoso_delight/run.sh \
  --image /workspace/tianyi/models/yoso_delight/warm-studio.jpg \
  --prompt 'Remove shadows and recover the surface colors.' \
  --seed 42 --output /outputs/diffuse.png
```

## Evaluation

ImgEdit Judge evaluates the diffuse images against the original benchmark instructions. It scored the 50 archived C500 outputs **0.430** and the A100 outputs **0.438**. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MUXIC500.py --model yoso_delight
```
