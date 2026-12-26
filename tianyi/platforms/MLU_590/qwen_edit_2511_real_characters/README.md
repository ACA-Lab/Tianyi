# Qwen Edit 2511 Anything to Real Characters on MLU590

This LoRA turns stylized characters into realistic photographs. The runner loads the Qwen Image Edit 2511 BF16 base and the author's LoRA from Hugging Face. It resizes the source to 512 × 512 and prepends the author's trigger phrase to the edit instruction. The ImgEdit run uses 16 steps and true CFG 4, matching the A100 evaluation. [Model card](https://huggingface.co/WarmBloodAban/Anything_to_Real_Characters_2511/tree/e8f98cb5f976c9431f2bef47bd1a97caa1ee4ce7)

Use the shared MLU590 image. [Build instructions](../../../../dockerfiles/README.md#mlu590-images)

Example input · [avatar.png](../../../models/qwen_edit_2511_real_characters/avatar.png)

```bash
tianyi/platforms/MLU_590/qwen_edit_2511_real_characters/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_real_characters/avatar.png \
  --prompt 'Render this illustration as a photograph. Keep the pose.' \
  --output /outputs/photograph.png
```

The evaluation downloads the same 50 ImgEdit inputs used on A100. The judge reads the benchmark instructions before the inference launcher adds the trigger phrase. [ImgEdit protocol](../../../../evaluation/imgedit/README.md)

```bash
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_real_characters
```
