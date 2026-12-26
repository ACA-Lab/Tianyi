# Qwen3-VL 8B Thinking MAX GGUF on MLU590

[Qwen3-VL 8B Thinking MAX](https://huggingface.co/prithivMLmods/Qwen3-VL-8B-Thinking-Unredacted-MAX-GGUF/tree/d551ee757e87be0c7f2de20fbe3176d526ffa181) describes an image in one sentence. Both the language model and vision projector use Q8_0 weights. The [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/836d57176dc699a726c55418e4f96b8ca628e1bf) backend runs the vision encoder and text decoder on one MLU590.

## Inference

Build the [shared MLU590 image](../../../../dockerfiles/README.md#mlu590-images). The first run downloads both GGUF files from Hugging Face. The launcher uses a 4,096-token context, at least 1,024 image tokens and greedy decoding with a 512-token limit.

Example input · [castle.jpg](../../../models/qwen3_vl_8b_thinking_max_gguf/castle.jpg)

```bash
bash tianyi/platforms/MLU_590/qwen3_vl_8b_thinking_max_gguf/run.sh \
  --image /workspace/tianyi/models/qwen3_vl_8b_thinking_max_gguf/castle.jpg \
  --output /outputs/caption.txt
```

## Evaluation

[COCO captioning](../../../../evaluation/coco_caption/README.md) uses 25 val2014 images and seeds 42–66. It compares the final captions with 126 references and reports CIDEr-D and BLEU-4 using the same tokenizer as A100.

```bash
python3 evaluation/coco_caption/evaluate_MLU590.py --model qwen3_vl_8b_thinking_max_gguf
```
