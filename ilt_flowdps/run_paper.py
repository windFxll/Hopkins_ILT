"""Run paired evaluation from a Hopkins_ILT checkout."""
import sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root / rel) for rel in ("ilt_flowdps/src", ".", "Hopkins", "Hopkins_surrogate", "ILT")]
if __name__ == "__main__":
    from ilt_flowdps.benchmark.paper import main
    main()
