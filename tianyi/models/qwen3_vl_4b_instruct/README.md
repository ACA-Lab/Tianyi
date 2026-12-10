# Qwen3-VL 4B Instruct

Generate a caption for an RGB image on one A100. The original run used BFLOAT16 and greedy decoding with a 512-token limit. [Model](https://huggingface.co/Qwen/Qwen3-VL-4B-Instruct/tree/ebb281ec70b05090aa6165b016eac8ec08e71b17)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen3_vl_4b_instruct/run.sh --image /workspace/tianyi/models/qwen3_vl_4b_instruct/castle.jpg --output /outputs/caption.txt
```

On the 25 COCO val2014 images, the recorded CIDEr-D was **0.299030** and BLEU-4 was **0.122083** with the run’s regex tokenizer. [Evaluation](../../../evaluation/coco_caption/README.md)

```bash
python3 evaluation/coco_caption/evaluate.py --model qwen3_vl_4b_instruct
```
