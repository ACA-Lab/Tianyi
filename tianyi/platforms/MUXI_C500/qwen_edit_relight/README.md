# Qwen Image Edit 2509 Relight on MetaX C500

Relight changes an image's lighting from a text instruction. It uses the original BF16 Qwen Image Edit 2509 checkpoint with the Relight and 8-step Lightning adapters, and renders at 896 × 512. The launcher downloads the three pinned snapshots from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Relight](https://huggingface.co/dx8152/Qwen-Image-Edit-2509-Relight/tree/f0d2f0b55c7b222c425ca3a7bf80ae7110bf2aae) · [Lightning](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [portrait.jpg](../../../models/qwen_edit_relight/portrait.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_relight/run.sh \
  --image /workspace/tianyi/models/qwen_edit_relight/portrait.jpg \
  --prompt 'Light the face with soft daylight from the left.' \
  --seed 42 --output /outputs/relit.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_relight --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_relight --phase generate
```

Share or copy `outputs/qwen_edit_relight/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_relight --phase score --a100-judge
```

The accepted C500 run scored **0.730** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
