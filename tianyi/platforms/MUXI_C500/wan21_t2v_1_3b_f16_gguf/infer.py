"""Run Wan2.1 T2V with the F16 GGUF transformer on MetaX C500."""

from pathlib import Path

from tianyi.models.wan21_t2v_1_3b_f16_gguf import infer

if __name__ == "__main__":
    infer.run_cli(infer.load_pipeline, Path(infer.__file__).with_name("config.json"))
