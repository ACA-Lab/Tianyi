# Qwen3-VL 8B Thinking MAX GGUF on Ascend 910B

The first run downloads the [Q8_0 model and vision projector](https://huggingface.co/prithivMLmods/Qwen3-VL-8B-Thinking-Unredacted-MAX-GGUF/tree/d551ee757e87be0c7f2de20fbe3176d526ffa181).

```bash
bash tianyi/platforms/Ascend_910B/qwen3_vl_8b_thinking_max_gguf/run.sh \
  --image /workspace/tianyi/models/qwen3_vl_8b_thinking_max_gguf/castle.jpg --output /outputs/caption.txt
```

Score captions on the same [25 COCO val2014 images](../../../../evaluation/coco_caption/) as A100.

```bash
python3 -m evaluation.coco_caption.evaluate_ascend910b --model qwen3_vl_8b_thinking_max_gguf
```
