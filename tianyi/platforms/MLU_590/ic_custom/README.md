# IC-Custom on MLU590

[TencentARC IC-Custom](https://github.com/TencentARC/IC-Custom/tree/660fd76463651420633c822ac117df0c9d55a31a) places a reference subject in a new scene from a text instruction. The position-free workflow builds a blank target and mask at the reference aspect ratio. It uses 30 BF16 denoising steps on MLU and decodes the result on CPU.

## Inference

Use the [MLU590 image](../../../../dockerfiles/Dockerfile_MLU590) and the [shared noise tables](../chronoedit_14b/README.md#inference). Request access to [FLUX.1 Fill](https://huggingface.co/black-forest-labs/FLUX.1-Fill-dev) and [Redux](https://huggingface.co/black-forest-labs/FLUX.1-Redux-dev) before the first run. The [A100 configuration](../../../models/ic_custom/config.json) pins the Hugging Face weights and the CLIP files on ModelScope.

Example input · [mug.png](../../../models/ic_custom/mug.png)

```sh
bash tianyi/platforms/MLU_590/ic_custom/run.sh \
  --image /workspace/tianyi/models/ic_custom/mug.png \
  --prompt 'Place the object on a wooden table in a sunny room.' \
  --seed 42 --output /outputs/custom.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model ic_custom
```

[ImgEdit](../../../../evaluation/imgedit/README.md) scores 50 edits. Each request has its own image seed. The two VAE encodes per request share one noise stream across the batch, so keep the original request order when comparing platforms.
