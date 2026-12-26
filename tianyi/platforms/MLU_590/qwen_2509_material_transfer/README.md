# Qwen Edit 2509 Material Transfer on MLU590

[Material Transfer](https://huggingface.co/oumoumad/Qwen-Edit-2509-Material-transfer) changes the surface of an object in a photograph to match a second image. The launcher downloads [Qwen Image Edit 2509](https://huggingface.co/Qwen/Qwen-Image-Edit-2509) and the step-4769 LoRA from Hugging Face. Both stay on one MLU590 in BF16.

## Inference

Pass the photograph first and the material sample second. The [shared configuration](../../../models/qwen_2509_material_transfer/config.json) sets the adapter weight to 1, true CFG to 4 and the sampling step count to 40.

Example inputs · [mug.png](../../../models/qwen_2509_material_transfer/mug.png) · [bench.jpg](../../../models/qwen_2509_material_transfer/bench.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen_2509_material_transfer/run.sh \
  --image /workspace/tianyi/models/qwen_2509_material_transfer/mug.png \
          /workspace/tianyi/models/qwen_2509_material_transfer/bench.jpg \
  --prompt 'Change the material of the mug to the wood of the bench in image 2.' \
  --seed 42 --output /outputs/linen-chair.png
```

## Evaluation

```bash
python3 evaluation/anyedit_material/evaluate_MLU590.py --model qwen_2509_material_transfer
```

The runner downloads [AnyEdit-Test](../../../../evaluation/anyedit_material/README.md) and scores the 50 original pairs with seeds 42–91. ImgEdit Judge sees the photograph, the reference and the result in that order. Its normalized mean was **0.484** on MLU590 and **0.500** on A100.
