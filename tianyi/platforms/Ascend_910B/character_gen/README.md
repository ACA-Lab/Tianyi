# CharacterGen on Ascend 910B

Generate four views from an RGBA image and reconstruct an untextured OBJ. The first run downloads [CharacterGen](https://huggingface.co/zjpshadow/CharacterGen) and [SD 2.1](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1).

```bash
bash tianyi/platforms/Ascend_910B/character_gen/run.sh --image tianyi/models/character_gen/avatar.png --output-dir /outputs/character_gen
```

Measure Chamfer distance on the [OpenGameArt character](https://opengameart.org/sites/default/files/gal.zip) with seed 42 and 20 DDIM steps.

```bash
bash tianyi/platforms/Ascend_910B/character_gen/run.sh --evaluate --output-dir /outputs/character_gen_eval
```
