# CharacterGen

Reconstruct a character mesh on one A100 from an RGBA character image. The first stage generates four views at 512 × 768 with 20 DDIM steps. The reconstruction stage exports an OBJ mesh without UVs or texture. [Author code](https://github.com/zjp-shadow/CharacterGen/tree/f329a835dbd5003060a5653eafd83d4d8868b043) · [Checkpoint](https://huggingface.co/zjpshadow/CharacterGen/tree/5b733f0e90d9fe51a126c8462ea33d49ae3bdabe) · [SD 2.1 base](config.json)

Example input · [avatar.png](avatar.png)

```bash
bash scripts/run_a100.sh a100-cu124-charactergen python -m tianyi.models.character_gen.infer \
    --image /workspace/tianyi/models/character_gen/avatar.png --output-dir /outputs/character_gen
```

The output directory contains the four views and `model-00.obj`. [Geometry evaluation](../../../evaluation/character_gen/README.md)
