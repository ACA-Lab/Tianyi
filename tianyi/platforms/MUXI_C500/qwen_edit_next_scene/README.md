# Qwen Edit 2509 Next Scene on MetaX C500

Next Scene is a Qwen Image Edit 2509 adapter for generating a new shot from an input image and a text instruction. The launcher fits the source within 768 × 768 and generates a 768 × 768 image in 20 steps. It downloads the pinned base model and adapter from Hugging Face. [Base model](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Next Scene adapter](https://huggingface.co/lovis93/next-scene-qwen-image-lora-2509/tree/9b9da698b8a5370efd875f18b1727cc1119f3863)

## Inference

Follow the [C500 setup](../README.md#setup) to build the image and select your card.

Example input · [kitchen-00.jpg](../../../models/qwen_edit_next_scene/kitchen-00.jpg)

```sh
bash tianyi/platforms/MUXI_C500/qwen_edit_next_scene/run.sh \
  --image /workspace/tianyi/models/qwen_edit_next_scene/kitchen-00.jpg \
  --prompt 'Add two people preparing breakfast together in the kitchen.' \
  --seed 42 --output /outputs/next_scene.png
```

## Evaluation

To reproduce the paired ImgEdit scores, prepare the 50 inputs and generate
the edits on C500.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_next_scene --phase prepare
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_next_scene --phase generate
```

Share or copy `outputs/qwen_edit_next_scene/imgedit50_muxic500/`
to the same path on the A100 host. Score the edits there.

```sh
python3 -m evaluation.imgedit.evaluate_MUXIC500 --model qwen_edit_next_scene --phase score --a100-judge
```

The accepted C500 run scored **0.726** on the [50-image ImgEdit benchmark](../../../../evaluation/imgedit/README.md).
