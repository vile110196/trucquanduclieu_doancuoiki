"""Chạy các notebook RT-IoT2022 theo thứ tự bằng kernel độc lập."""

import argparse
import os
from pathlib import Path
import time


def main():
    from nbclient import NotebookClient
    import nbformat

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-step", type=int, choices=range(1, 8), default=1)
    parser.add_argument("--to-step", type=int, choices=range(1, 8), default=7)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    local_kernel = root / ".verification" / "kernel"
    local_kernel.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("IPYTHONDIR", str(local_kernel / "ipython"))
    os.environ.setdefault("JUPYTER_RUNTIME_DIR", str(local_kernel / "runtime"))
    notebooks = sorted((root / "notebooks").glob("0[1-7]_*.ipynb"))
    if len(notebooks) != 7 or args.from_step > args.to_step:
        parser.error("Cần đủ bảy notebook và khoảng bước hợp lệ.")
    for path in notebooks[args.from_step-1:args.to_step]:
        start = time.perf_counter()
        print(f"RUN {path.name}", flush=True)
        notebook = nbformat.read(path, as_version=4)
        NotebookClient(notebook, timeout=1800, kernel_name="python3",
                       resources={"metadata": {"path": str(root)}}).execute()
        nbformat.write(notebook, path)
        print(f"OK  {path.name} ({time.perf_counter()-start:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
