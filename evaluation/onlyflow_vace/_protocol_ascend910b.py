import os

if __name__ == "__main__":
    os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
    from evaluation.onlyflow_vace.protocol import main

    main(device="cpu")
