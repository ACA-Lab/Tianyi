# LLaVA Llama 3 8B v1.1

Generate a caption for an RGB image on one A100. The original run used FLOAT16 and greedy decoding with a 512-token limit. [Model](https://huggingface.co/xtuner/llava-llama-3-8b-v1_1-transformers/tree/b20fb3040caaf5d0b3751c0d86a94efdf5bb007d)

Example input · [castle.jpg](castle.jpg)

```bash
bash tianyi/models/llava_llama3_8b_v11/run.sh --image /workspace/tianyi/models/llava_llama3_8b_v11/castle.jpg --output /outputs/caption.txt
```

On the 25 COCO val2014 images, the recorded CIDEr-D was **0.843775** and BLEU-4 was **0.202780** with the run’s regex tokenizer. [Evaluation](../../../evaluation/coco_caption/README.md)

```bash
python3 evaluation/coco_caption/evaluate.py --model llava_llama3_8b_v11
```
