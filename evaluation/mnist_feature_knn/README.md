# MNIST frozen-feature 1-NN

This probe measures digit recognition using the vision model's frozen features. The support set contains the first 100 training examples of each digit in original IDX order. The query set takes the first 100 per digit from the separate official test split. Torchvision downloads the four original MNIST files. [MNIST dataset implementation](https://github.com/pytorch/vision/blob/v0.21.0/torchvision/datasets/mnist.py)

```sh
python3 evaluation/mnist_feature_knn/evaluate.py --model dinov3_vits16plus
```

The evaluator replicates each grayscale image into RGB, applies the model's image processor and extracts final-layer CLS tokens in batches of 32 on one A100. It L2-normalizes the FP32 vectors and assigns the label of the training example with the highest cosine similarity. Each prediction records both original IDX positions, the digit labels and the cosine score. The metric averages over all 1,000 queries and also reports accuracy by digit.

On C500, build the shared image and set `MUXI_RENDER_DEVICE` to the allocated render node. Both platforms use the same FP32 preprocessing, batch size of 32, and cosine scorer. [C500 image](../../dockerfiles/Dockerfile_MUXIC500)

```sh
python3 -m evaluation.mnist_feature_knn.evaluate_MUXIC500 --model dinov3_vits16plus
```

The C500 evaluator writes `predictions.jsonl` and `metrics.json` to `outputs/dinov3_vits16plus/mnist_feature_knn_muxic500/`.
