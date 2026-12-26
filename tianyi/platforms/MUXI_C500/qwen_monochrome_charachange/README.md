# Qwen Image Edit 2511 Monochrome Charachange on MetaX C500

This [adapter](https://huggingface.co/nappa114514/Qwen-Image-Edit-2511-monochrome-charachange)
replaces a character in the first image with the character shown in the second.

## Inference

Build the [shared image](../../../../dockerfiles/Dockerfile_MUXIC500) and set
`MUXI_RENDER_DEVICE` to the allocated render node. The first run downloads the weights from Hugging Face.

Example inputs · [avatar.png](../../../models/qwen_monochrome_charachange/avatar.png) · [mannequin.png](../../../models/qwen_monochrome_charachange/mannequin.png)

```sh
bash tianyi/platforms/MUXI_C500/qwen_monochrome_charachange/run.sh \
  --image /workspace/tianyi/models/qwen_monochrome_charachange/avatar.png \
          /workspace/tianyi/models/qwen_monochrome_charachange/mannequin.png \
  --prompt 'Replace the character in the first image with the one in the second image.' \
  --seed 42 --output /outputs/result.png
```

The BF16 pipeline resizes both inputs to 512×512 and generates a 768×768 image
in 16 steps with true CFG 4 and adapter weight 1.

## Evaluation

The [character replacement benchmark](../../../../evaluation/character_replacement/README.md)
uses 50 pairs. Only the judge receives the paired target.

```sh
python3 -m evaluation.character_replacement.evaluate_MUXIC500 --model qwen_monochrome_charachange
```
