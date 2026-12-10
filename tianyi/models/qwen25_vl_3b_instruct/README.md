# Qwen2.5-VL 3B Instruct

Generate a caption for an RGB image on one A100. The original run used FLOAT16 and greedy decoding with a 512-token limit. [Model](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/tree/66285546d2b821cf421d4f5eb2576359d3770cd3)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/qwen25_vl_3b_instruct/run.sh --image /workspace/tianyi/models/qwen25_vl_3b_instruct/castle.jpg --output /outputs/caption.txt
```

On the 25 COCO val2014 images, the recorded CIDEr-D was **0.861716** and BLEU-4 was **0.218847** with the run’s regex tokenizer. [Evaluation](../../../evaluation/coco_caption/README.md)

```bash
python3 evaluation/coco_caption/evaluate.py --model qwen25_vl_3b_instruct
```
