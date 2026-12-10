# Qwen3-VL 8B Instruct

Generate a caption for an RGB image on one A100. The original run used BFLOAT16 and greedy decoding with a 512-token limit. [Model](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen3_vl_8b_instruct/run.sh --image /workspace/tianyi/models/qwen3_vl_8b_instruct/castle.jpg --output /outputs/caption.txt
```

On the 25 COCO val2014 images, the recorded CIDEr-D was **0.462366** and BLEU-4 was **0.132327** with the run’s regex tokenizer. [Evaluation](../../../evaluation/coco_caption/README.md)

```bash
python3 evaluation/coco_caption/evaluate.py --model qwen3_vl_8b_instruct
```
