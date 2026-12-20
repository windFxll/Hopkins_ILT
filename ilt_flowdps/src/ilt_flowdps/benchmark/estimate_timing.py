"""Subtract recorded scheduled waits from a local paired-study run."""
import argparse
import json
from pathlib import Path
import numpy as np
from .paper_report import records
from .report import write_csv,write_json

def wait_count(row):
    k,j,n=(int(row[v]) for v in ("nfe","inner","tv_steps"))
    family=row["family"]
    if family in ("sft","original"):
        if j!=3:
            raise ValueError("11 waits per NFE was audited only for inner_steps=3")
        prefix=11*k
    elif family=="flowdps":
        prefix=k*(1+2*j)
    elif family=="bbdm":
        prefix=2*k
    elif family in ("proxy","socs"):
        prefix=0
    else:
        raise ValueError("Unverified pacing path")
    return prefix+3*n+int(k>0 and n>0)

def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--run",type=Path,required=True)
    cli.add_argument("--output",type=Path,required=True)
    args=cli.parse_args()
    cfg=json.loads((args.run/"run_config.json").read_text())
    runtime=cfg["runtime"]
    wait=float(runtime["idle_seconds"])
    if not runtime.get("local_pacing") or wait!=.1:
        raise ValueError("Requires an original workstation run recording local_pacing=true and idle_seconds=0.1")
    rows=[]
    for r in records(args.run/"solutions.csv"):
        if r["family"] in ("target","teacher"):
            continue
        n=wait_count(r)
        seconds=float(r["seconds"])
        adjusted=seconds-wait*n
        if adjusted<=0:
            raise ValueError("Wait count inconsistent with timer")
        rows.append(dict(source=r["source"],sample_id=r["sample_id"],method=r["method"],
                         seconds=seconds,waits=n,subtract_s=wait*n,estimated_s=adjusted))
    args.output.mkdir(parents=True,exist_ok=False)
    write_csv(args.output/"per_sample.csv",rows)
    write_csv(args.output/"summary.csv",[dict(source=source,method=method,n=len(g),
        seconds=float(np.mean([r["seconds"] for r in g])),estimated_s=float(np.mean([r["estimated_s"] for r in g])))
        for source,method in dict.fromkeys((r["source"],r["method"]) for r in rows)
        for g in [[r for r in rows if (r["source"],r["method"])==(source,method)]]])
    write_json(args.output/"protocol.json",dict(idle_seconds=wait,
        interpretation="Estimate from scheduled waits. Synchronization, oversleep and hardware state remain.",
        excludes="warmup, diagnostic snapshots, final scoring and sample cooldown"))

if __name__=="__main__":
    main()
