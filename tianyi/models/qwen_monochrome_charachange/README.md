# Qwen Image Edit 2511 Monochrome Charachange

The pipeline edits a source image using a second image for the replacement character’s appearance. It loads the `rch2_004` adapter at weight 1.0 on the BF16 Qwen Image Edit 2511 base with sequential CPU offload. Each generation input was converted to RGB and resized to 512 × 512. The Judge used the original image sizes. The run used 768 × 768 output, 16 steps, true CFG 4.0, a one-space negative prompt and a CPU generator. [Adapter](https://huggingface.co/nappa114514/Qwen-Image-Edit-2511-monochrome-charachange/tree/e0100f9c5f67df0c2802b172cecc72f3a8c68b16) · [Base](https://huggingface.co/Qwen/Qwen-Image-Edit-2511/tree/6f3ccc0b56e431dc6a0c2b2039706d7d26f22cb9)

Example inputs · [avatar.png](avatar.png) · [mannequin.png](mannequin.png)

```sh
bash tianyi/models/qwen_monochrome_charachange/run.sh \
  --image /workspace/tianyi/models/qwen_monochrome_charachange/avatar.png \
          /workspace/tianyi/models/qwen_monochrome_charachange/mannequin.png \
  --prompt 'Replace the character in the first image with the one in the second image.' \
  --seed 42 --output /outputs/result.png
```

## Evaluation

```sh
python3 -m evaluation.character_replacement.evaluate --model qwen_monochrome_charachange
```

Run `M001319-edit-08` scored all 50 examples on one A100-SXM4-40GB. The mean was **3.58/5 (0.716)**, and all 50 replies followed the Judge’s dimension-order instruction. The scorer also sees the paired target supplied by the source dataset. [Dataset, input order and scoring](../../../evaluation/character_replacement/README.md)
