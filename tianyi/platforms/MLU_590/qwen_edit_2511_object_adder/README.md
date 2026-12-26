# Qwen Image Edit 2511 Object Adder on MLU590

Object Adder is a LoRA for inserting objects into an existing image from a text instruction. The launcher downloads the pinned Qwen Image Edit 2511 base and LoRA from Hugging Face. It uses the original RGB input, BF16 and 20 steps at true CFG 1, with a 768 × 768 output. Sequential offload stores the weights in host memory between MLU forwards.

## Inference

Example input · [bench.jpg](../../../models/qwen_edit_2511_object_adder/bench.jpg)

```sh
bash tianyi/platforms/MLU_590/qwen_edit_2511_object_adder/run.sh \
  --image /workspace/tianyi/models/qwen_edit_2511_object_adder/bench.jpg \
  --prompt 'Add a red umbrella beside the bench.' \
  --seed 42 --output /outputs/objects.png
```

## Evaluation

```sh
python3 evaluation/imgedit/evaluate_MLU590.py --model qwen_edit_2511_object_adder
```

The evaluator downloads the 50 ImgEdit examples and scores the generated images on MLU590. The archived normalized scores were 0.638 on MLU590 and 0.618 on A100. The scores and Judge replies are saved under `outputs/qwen_edit_2511_object_adder/imgedit50-mlu590/`. [ImgEdit evaluation](../../../../evaluation/imgedit/README.md)
