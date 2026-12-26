"""Run the ExpressionControl happy LoRA on MetaX C500."""

from runpy import run_module

if __name__ == "__main__":
    run_module("tianyi.models.expression_control.infer", run_name="__main__")
