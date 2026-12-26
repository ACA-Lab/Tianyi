"""Keep the MAXIM SavedModel layout and TensorFlow resize operations."""

from tf2onnx import convert, optimizer

if __name__ == "__main__":
    optimizer._optimizers.clear()
    convert.main()
