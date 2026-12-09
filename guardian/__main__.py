"""python -m guardian [seeds]: print the benchmark table in the terminal."""
import sys
import pandas as pd
from .evaluate import benchmark, aggregate

n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
pd.set_option("display.width", 200, "display.max_columns", 20)
print(aggregate(benchmark(n)).round(2).to_string(index=False))
