# Qwen2.5-VL 7B Instruct

Generate a caption for an RGB image on one A100. The original run used BFLOAT16 and greedy decoding with a 512-token limit. [Model](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct/tree/cc594898137f460bfe9f0759e9844b3ce807cfb5)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen25_vl_7b_instruct/run.sh --image /workspace/tianyi/models/qwen25_vl_7b_instruct/castle.jpg --output /outputs/caption.txt
```

On the 25 COCO val2014 images, the recorded CIDEr-D was **0.382869** and BLEU-4 was **0.153729** with the run’s regex tokenizer. [Evaluation](../../../evaluation/coco_caption/README.md)

```bash
python3 evaluation/coco_caption/evaluate.py --model qwen25_vl_7b_instruct
```
