# Qwen Edit General Remover on MetaX C500

General Remover uses a Qwen Image Edit adapter to remove objects described in a text instruction. The launcher resizes the input to 512 × 512 and generates the edit in 50 steps. It downloads the pinned base model and adapter from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit/tree/ac7f9318f633fc4b5778c59367c8128225f1e3de) · [Remover adapter](https://huggingface.co/starsfriday/Qwen-Image-Edit-Remover-General-LoRA/tree/56f3e54794cfd0181ad18e40fe144cebff014708)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [castle.jpg](../../../models/qwen_edit_general_remover/castle.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_general_remover/run.sh \
  --image /workspace/tianyi/models/qwen_edit_general_remover/castle.jpg \
  --prompt 'Remove the tallest tower from the castle.' \
  --seed 42 --output /outputs/edit.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_general_remover --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_general_remover --phase generate
```

Share or copy `outputs/qwen_edit_general_remover/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_general_remover --phase score --a100-judge
```

The accepted C500 run scored **0.636** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
