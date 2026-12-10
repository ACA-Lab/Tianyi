# Qwen3-VL 8B Thinking MAX GGUF

Caption an image on one A100 using the pinned Q8_0 language model and Q8_0 vision projector. The launcher downloads both files from Hugging Face and uses the shared CUDA 12.4 llama.cpp runtime. [Checkpoint](https://huggingface.co/prithivMLmods/Qwen3-VL-8B-Thinking-Unredacted-MAX-GGUF/tree/d551ee757e87be0c7f2de20fbe3176d526ffa181) · [llama.cpp](https://github.com/ggml-org/llama.cpp/tree/836d57176dc699a726c55418e4f96b8ca628e1bf)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen3_vl_8b_thinking_max_gguf/run.sh \
  --image /workspace/tianyi/models/qwen3_vl_8b_thinking_max_gguf/castle.jpg --output /outputs/caption.txt
python3 -m evaluation.coco_caption.evaluate --model qwen3_vl_8b_thinking_max_gguf
```

The archived 25-image COCO val2014 evaluation scored **0.272688 CIDEr-D** and **0.108645 BLEU-4** with the recorded regex tokenizer. It uses greedy decoding, a 512-token limit and seeds 42–66. [Evaluation protocol](../../../evaluation/coco_caption/README.md)
