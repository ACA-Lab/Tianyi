# Qwen Image Edit InScene

InScene generates a new shot from a reference image. The runner loads the InScene 0.7 LoRA into the BF16 Qwen Image Edit base, resizes the source to 512 × 512, and adds the author's scene prompt prefix. The A100 launcher uses sequential CPU offload. [InScene adapter](https://huggingface.co/peteromallet/Qwen-Image-Edit-InScene/tree/633967b3b1de7dcdac588470f0ba4ab66e1cb291) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de)

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```sh
bash tianyi/models/peteromallet_qwen_edit_inscene/run.sh \
  --image /workspace/tianyi/models/peteromallet_qwen_edit_inscene/kitchen-00.jpg \
  --prompt 'Show the kitchen from a closer angle.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model peteromallet_qwen_edit_inscene
```

The ImgEdit run uses 50 steps, true CFG 4, a one-space negative prompt, and CPU seeds 42–91. The archived run `M001532-edit-08` sent the original ImgEdit instructions directly and scored 0.678. [Evaluation protocol](../../../evaluation/imgedit/README.md)
