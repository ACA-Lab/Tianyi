# Qwen2.5-VL-7B-Instruct-AWQ

Answer a question about an RGB image using the published 4-bit AWQ checkpoint, FP16 compute, SDPA attention and the model's slow processor. Decoding is greedy, with a limit of 16 new tokens. [Checkpoint](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct-AWQ/tree/536a35794df8831aa814970ee8f89eff577e7718)

Example input · [person.jpg](person.jpg)

```sh
bash tianyi/models/qwen25_vl_7b_awq/run.sh --image /workspace/tianyi/models/qwen25_vl_7b_awq/person.jpg --prompt "Describe what the person is wearing."
python3 evaluation/coco_spatial_vqa/evaluate.py --model qwen25_vl_7b_awq
```

Two A100s answered 50 questions each. The model answered 36/50 above and 33/50 below questions correctly, for an exact-match accuracy of **0.69**. [COCO spatial VQA evaluation](../../../evaluation/coco_spatial_vqa/README.md)
