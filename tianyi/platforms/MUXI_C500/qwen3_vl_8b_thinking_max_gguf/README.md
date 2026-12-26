# Qwen3-VL 8B Thinking MAX GGUF on MetaX C500

Qwen3-VL generates a caption from an image and a prompt. The runner downloads the [Q8_0 language model and vision projector](https://huggingface.co/prithivMLmods/Qwen3-VL-8B-Thinking-Unredacted-MAX-GGUF/tree/d551ee757e87be0c7f2de20fbe3176d526ffa181) and runs them with llama.cpp on one C500.

## Inference

Set `MUXI_RENDER_DEVICE` to your allocated render node. Run from the repository root.

Example input · [castle.jpg](../../../models/qwen3_vl_8b_thinking_max_gguf/castle.jpg)

~~~bash
bash tianyi/platforms/MUXI_C500/qwen3_vl_8b_thinking_max_gguf/run.sh \
  --image /workspace/tianyi/models/qwen3_vl_8b_thinking_max_gguf/castle.jpg \
  --output /outputs/caption.txt
~~~

The runner uses greedy decoding, a 4,096-token context and at least 1,024 image tokens. It generates up to 512 tokens and saves the final caption.

## Evaluation

The [COCO captioning evaluation](../../../../evaluation/coco_caption/) downloads 25 validation images and reports CIDEr-D and BLEU-1 through BLEU-4 against the human captions.

~~~bash
python3 -m evaluation.coco_caption.evaluate_MUXIC500 --model qwen3_vl_8b_thinking_max_gguf
~~~
