# Qwen Image Edit 2509 Apply Texture on MLU590

[Apply Texture v2](https://huggingface.co/tarn59/apply_texture_qwen_image_edit_2509) changes the surface of an object in a photograph. The launcher downloads the LoRA and [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) from Hugging Face. It loads layers from host memory as needed and runs them in BF16 on one MLU590.

## Inference

Name the texture and the object in the prompt. The [shared configuration](../../../models/qwen_edit_apply_texture/config.json) sets the adapter weight to 1, true CFG to 4 and guidance to 1 for 40 steps.

Example input · [castle.jpg](../../../models/qwen_edit_apply_texture/castle.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_apply_texture/run.sh \
  --image /workspace/tianyi/models/qwen_edit_apply_texture/castle.jpg \
  --prompt 'Apply crochet texture to the castle tower' \
  --seed 42 --output /outputs/crochet.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_apply_texture
```

The [ImgEdit runner](../../../../evaluation/imgedit/README.md) pairs 50 source images with the [crochet instructions](../../../models/qwen_edit_apply_texture/imgedit_instructions.json) and uses seeds 42–91. ImgEdit Judge gave the results a normalized mean of **0.618** on MLU590 and **0.612** on A100.
