# Qwen Edit 2509 Multiple Characters on MLU590

Multiple Characters is a LoRA for adding people to a scene from a reference
image and a text instruction. The runner downloads Qwen Image Edit 2509, the
Multiple Characters adapter and the Lightning 8-step V1.1 adapter from Hugging
Face. It activates both adapters at weight 1.0, resizes the reference to fit
768 × 768 with Lanczos and uses BF16, eight steps and true CFG 1.
[Author checkpoint](https://huggingface.co/YaoJiefu/multiple-characters/tree/d006b0d4820fa887704f83e023a47dbc6b93854f)

Run from the repository root with the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images).

Example input · [kitchen-00.jpg](../../../models/qwen_edit_multiple_characters/kitchen-00.jpg)

```bash
tianyi/platforms/MLU_590/qwen_edit_multiple_characters/run.sh \
  --image /workspace/tianyi/models/qwen_edit_multiple_characters/kitchen-00.jpg \
  --prompt 'Add two people preparing breakfast together in the kitchen.' \
  --seed 42 --output /outputs/edited.png
```

ImgEdit downloads 50 images and scores the edits against their corresponding
instructions. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_multiple_characters
```
