"""Run the BF16 Plushie Kontext pipeline on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.plushie_kontext_lora.infer", run_name="__main__")
