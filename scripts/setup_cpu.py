"""Install the locked research stack with a matching CPU wheel in a separate venv.

See https://docs.astral.sh/uv/guides/integration/pytorch/ and
https://docs.astral.sh/uv/concepts/projects/sync/#exporting-the-lockfile.
"""
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PYTHON = ROOT / ".venv-audit" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")


def main():
    """Keep the original training environment and CUDA lock intact."""
    os.chdir(ROOT)
    if not PYTHON.is_file():
        subprocess.run(["uv", "venv", ".venv-audit", "--python", "3.12"], check=True)
    export = subprocess.check_output(
        ["uv","export","--locked","--no-hashes","--no-emit-project","--no-header","--no-annotate"],
        text=True,
    )
    lines = export.splitlines()
    torch, = [l.split("+")[0] for l in lines if l.startswith("torch==")]
    pip = ["uv","pip","install","--python",str(PYTHON)]
    cpu = torch if sys.platform=="darwin" else torch+"+cpu"
    subprocess.run(pip+[cpu,"--index","https://download.pytorch.org/whl/cpu"],check=True)
    pinned = [l for l in lines if not l.startswith(("torch==","cuda-","nvidia-","triton=="))]
    subprocess.run(pip+["--no-deps","-r","-","-e","."],input="\n".join(pinned),text=True,check=True)
    subprocess.run(["uv","pip","check","--python",str(PYTHON)],check=True)
    subprocess.run([str(PYTHON),"-c","import torch; assert torch.version.cuda is None and torch.version.hip is None; print(torch.__version__)"],check=True)


if __name__=="__main__":
    main()
