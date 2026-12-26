# ICEdit MoE LoRA

ICEdit places two copies of the source side by side, masks the right half and applies its diptych instruction. The returned right half is scored against the original input and instruction. The BF16 FLUX.1 Fill base runs on one A100 with model CPU offload, a CPU generator, 28 steps and guidance 50. This adapter uses the authors’ modified Diffusers 0.32.2 and PEFT 0.14.0, installed together in the image. The archived base snapshot is downloaded from ModelScope and the LoRA from Hugging Face. [Scored adapter](https://huggingface.co/sanaka87/ICEdit-MoE-LoRA/tree/b244338fc5b711e2bf3813dd1dac80e38d261286) · [Base weights and license](https://modelscope.cn/models/AI-ModelScope/FLUX.1-Fill-dev) · [ICEdit source and noncommercial license](https://github.com/River-Zhang/ICEdit/tree/74a8f830292b420e96255189a68a183e6b10bcfe)

Example input · [castle.jpg](castle.jpg)

```sh
bash tianyi/models/icedit_moe_lora/run.sh \
  --image /workspace/tianyi/models/icedit_moe_lora/castle.jpg \
  --prompt 'Turn the castle into a watercolor painting.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```bash
python3 evaluation/imgedit/evaluate.py --model icedit_moe_lora
```

Archived run `M001771-edit-07` scored 50 images with a mean of **3.15/5 (0.630)**. The reported mean includes 18 responses that violated the rubric’s score-order instruction. [Benchmark and Judge](../../../evaluation/imgedit/README.md)
