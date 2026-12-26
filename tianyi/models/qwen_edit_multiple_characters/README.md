# Qwen Edit 2509 Multiple Characters

The 2509 pipeline activates the multiple-characters adapter and the Lightning 8-step V1.1 adapter at weight 1.0 each. Inputs are resized with Lanczos to fit 768 × 768, preserving aspect ratio. Sequential CPU offload keeps the BF16 weights on one A100. The run used 8 steps, true CFG 1 and a CPU generator seeded per fixture.

Example input · [kitchen-00.jpg](kitchen-00.jpg)

```sh
bash tianyi/models/qwen_edit_multiple_characters/run.sh \
  --image /workspace/tianyi/models/qwen_edit_multiple_characters/kitchen-00.jpg \
  --prompt 'Add two people preparing breakfast together in the kitchen.' \
  --seed 42 --output /outputs/edited.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate.py --model qwen_edit_multiple_characters
```

The single-A100 run used Diffusers 0.36.0 and Transformers 4.56.0. [Base revision](https://huggingface.co/Qwen/Qwen-Image-Edit-2509/tree/d3968ef930e841f4c73640fb8afa3b306a78167e) · [Adapter revision](https://huggingface.co/YaoJiefu/multiple-characters/tree/d006b0d4820fa887704f83e023a47dbc6b93854f) · [Lightning revision](https://huggingface.co/lightx2v/Qwen-Image-Lightning/tree/e74da8d4e71a54b341de86aa9f8d2509165aa513)

Archived run `M002298-edit-03` generated and scored 50 images. Its ImgEdit Judge mean was **3.61/5 (0.722)**. The 16 responses that violated the rubric’s ordering constraint retained their original scores. [ImgEdit evaluation](../../../evaluation/imgedit/README.md)
