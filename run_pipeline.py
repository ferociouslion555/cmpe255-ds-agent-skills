"""Entry point.

    python run_pipeline.py --dataset titanic                 # Cohere (needs COHERE_API_KEY)
    python run_pipeline.py --dataset adult
    python run_pipeline.py --dataset titanic --inject-leak   # show the critic catching a leak
    python run_pipeline.py --dataset titanic --backend offline   # no API key, rule-based agents
"""
import argparse
import os
from pathlib import Path

from dsagents.llm import make_llm
from dsagents.orchestrator import Run


def load_dotenv(path: Path = Path(".env")):
    if path.exists():
        for line in path.read_text().splitlines():
            if "=" in line and not line.strip().startswith("#"):
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["titanic", "adult"], required=True)
    ap.add_argument("--backend", choices=["cohere", "offline"], default="cohere")
    ap.add_argument("--inject-leak", action="store_true")
    ap.add_argument("--out", default="runs")
    a = ap.parse_args()
    load_dotenv()
    llm = make_llm(a.backend)
    out_root = Path(a.out) if a.backend == "cohere" else Path(a.out) / "offline"
    Run(a.dataset, llm, out_root, inject_leak=a.inject_leak).execute()


if __name__ == "__main__":
    main()
