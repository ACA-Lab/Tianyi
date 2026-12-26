# CharacterGen on MLU590

[CharacterGen](https://github.com/zjp-shadow/CharacterGen/tree/f329a835dbd5003060a5653eafd83d4d8868b043) reconstructs a mesh from a single RGBA image. It generates four 512 × 768 views with 20 DDIM steps and guidance 5. The reconstruction model reads the views in order 1, 3, 0, 2 and exports an untextured OBJ.

## Inference

The first run downloads [CharacterGen](https://huggingface.co/zjpshadow/CharacterGen) from Hugging Face and Stable Diffusion 2.1 from ModelScope.

Example input · [avatar.png](../../../models/character_gen/avatar.png)

```sh
bash tianyi/platforms/MLU_590/character_gen/run.sh \
  --image /workspace/tianyi/models/character_gen/avatar.png --seed 42 \
  --output-dir /outputs/character_gen
```

The four images are in `outputs/character_gen/views`. The mesh is `outputs/character_gen/model-00.obj`.

## Evaluation

```sh
python3 evaluation/character_gen/evaluate_MLU590.py --model character_gen
```

The [single-character test](../../../../evaluation/character_gen/README.md) downloads the OpenGameArt mesh and renders its front view. The A100 and MLU590 entries use the same height normalization and sample 20,000 points per mesh. Lower Chamfer-L1 is better. See `outputs/character_gen/geometry-mlu590/metrics.json`.
