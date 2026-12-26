# Klein Object Remove LoRA on MLU590

This FLUX.2 Klein Base LoRA removes a highlighted object and fills the surrounding area. Both runners use the same BF16 base, adapter weight 1.1, 28 steps and guidance 5. The pipeline derives the output dimensions from the input. [Model settings](../../../models/klein_object_remove_lora/README.md)

Example input · [marked-sign.png](../../../models/klein_object_remove_lora/marked-sign.png)

```sh
bash tianyi/platforms/MLU_590/klein_object_remove_lora/run.sh \
  --image /workspace/tianyi/models/klein_object_remove_lora/marked-sign.png \
  --prompt 'Remove the marked sign.' \
  --seed 42 --output /outputs/edited.png
```

ImgEdit evaluates the 50 fixed fixtures with the shared BF16 Judge. [Evaluation](../../../../evaluation/imgedit/README.md)

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model klein_object_remove_lora
```
