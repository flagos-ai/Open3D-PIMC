import os
import subprocess
import sys


def _find_binary():
    # Prefer the binary bundled alongside the Python extension libraries.
    bin_dir = os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "..", "..", "_mlir_libs"
    )
    bin_path = os.path.join(bin_dir, "torch-mlir-opt")
    if os.path.isfile(bin_path):
        return bin_path
    return None


def main():
    cmd = [_find_binary()] if _find_binary() else ["torch-mlir-opt"]
    cmd.extend(sys.argv[1:])
    try:
        subprocess.check_call(cmd)
    except subprocess.CalledProcessError as e:
        sys.exit(e.returncode)
    except FileNotFoundError:
        print(
            "torch-mlir-opt binary not found. "
            "Ensure the wheel includes the binary under _mlir_libs/ "
            "or that torch-mlir-opt is on PATH.",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
