from IPython.display import display, Code
from pathlib import Path

def show(name):
    path = Path(__file__).parent / (name + ".py")

    if path.exists():
        source = path.read_text(encoding="utf-8")
        display(Code(source, language="python"))
    else:
        print("Program not found:", name)


def __getattr__(name):
    path = Path(__file__).parent / (name + ".py")

    if path.exists():
        return lambda: show(name)

    raise AttributeError(f"No program named '{name}'")