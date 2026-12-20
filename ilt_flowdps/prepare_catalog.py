"""Index externally transferred weights and the matching SFT run configuration."""
import argparse
import csv
from hashlib import sha256
from pathlib import Path

NAMES=["rf-pretrain-step035000.pt","sft-late-tv-8x3-grad01-best-step024000.pt","proxy-k8-cnn-default.pt","run_config.json"]

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("catalog",type=Path)
    cli.add_argument("--with-bbdm",action="store_true")
    args=cli.parse_args()
    files=NAMES+(["bbdm-base32-best-step211000.pt"] if args.with_bbdm else [])
    rows=[]
    for name in files:
        p=args.catalog/name
        rows.append(dict(filename=name,sha256=sha256(p.read_bytes()).hexdigest()))
    with (args.catalog/"manifest.csv").open("x",encoding="utf-8",newline="") as f:
        w=csv.DictWriter(f,fieldnames=["filename","sha256"])
        w.writeheader()
        w.writerows(rows)
    print("Catalog created. Evaluation verifies the training/checkpoint contracts independently.")

if __name__=="__main__":
    main()
