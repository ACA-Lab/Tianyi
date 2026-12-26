# Klein Base 4B Spritesheet LoRA

The archived fixture binding supplies the original RGB image to the model at a requested output size of 512 × 512. The model receives the prefix `2x2 sprite sheet` before the fixture prompt. The Judge sees the original instruction. Sampling uses BF16, model CPU offload, 8 steps, guidance 4.0 and a CPU seed. The pipeline uses Diffusers 0.37.0 and Transformers 4.51.3. The base pipeline files match the [scored release](https://modelscope.cn/models/black-forest-labs/FLUX.2-klein-base-4B/files?Revision=b015ee8aaeadbaf3242afc5b36249b38f2c6f7cd). [Adapter revision](https://huggingface.co/fal/flux-2-klein-4b-spritesheet-lora/tree/6d3128f9223f585251ad3a02dd0d8082c9b5ca3f) · [Base revision](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B/tree/a3b4f4849157f664bdbc776fd7453c2783562f4d)

Example input · [avatar.png](avatar.png)

```sh
bash tianyi/models/klein_spritesheet_lora/run.sh \
  --image /workspace/tianyi/models/klein_spritesheet_lora/avatar.png \
  --prompt 'A sprite sheet of this character walking.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model klein_spritesheet_lora
```

Archived run `M000627-edit-04` generated and scored all 50 images. Its ImgEdit Judge mean was **2.41/5 (0.482)**. The 7 responses that violated the rubric's ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
