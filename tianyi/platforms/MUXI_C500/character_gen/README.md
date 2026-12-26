# CharacterGen on MetaX C500

[CharacterGen](https://github.com/zjp-shadow/CharacterGen) reconstructs a
character mesh from a single RGBA image. It generates four 512 × 768 views
with 20 DDIM steps and guidance 5, then exports an OBJ without UVs or textures.

## Inference

Use the shared C500 image and set `MUXI_RENDER_DEVICE` to the assigned render
node.
On first use the model downloads the [CharacterGen weights](https://huggingface.co/zjpshadow/CharacterGen)
and [Stable Diffusion 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1).

Example input · [avatar.png](../../../models/character_gen/avatar.png)

```sh
bash tianyi/platforms/MUXI_C500/character_gen/run.sh \
  --image /workspace/tianyi/models/character_gen/avatar.png \
  --output-dir /outputs/character_gen
```

The four views are in `outputs/character_gen/views`. The mesh is
`outputs/character_gen/model-00.obj`.

## Evaluation

The [geometry evaluation](../../../../evaluation/character_gen/README.md)
renders one OpenGameArt character and computes Chamfer-L1 against its original mesh.

```sh
python3 -m evaluation.character_gen.evaluate_MUXIC500 --model character_gen
```
