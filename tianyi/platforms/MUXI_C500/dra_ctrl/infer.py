"""Apply DRA-Ctrl style transfer on MetaX C500."""

from tianyi.models.dra_ctrl.infer import initialize, run

if __name__ == "__main__":
    run(initialize)
