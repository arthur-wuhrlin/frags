import time
import importlib
import argparse
from pathlib import Path
from tqdm import tqdm
from tabulate import tabulate

def benchmark(method, *args, iterations=100000):
    # Warm-up
    for _ in range(10):
        method(*args)
    # Timed run
    start = time.perf_counter()
    for _ in tqdm(range(iterations), leave=False):
        method(*args)
    return time.perf_counter() - start

def load_benchmark_file(file_name):
    module_name = f"benchmarks.{file_name.stem}"
    module = importlib.import_module(module_name)
    return getattr(module, "BENCHMARKS", {})
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--file", required=True, help="Benchmark file (e.g., zmq_send)")
    parser.add_argument("--methods", nargs="*", default=[], help="Specific methods to run")
    parser.add_argument("--iterations", type=int, default=100000)
    parser.add_argument("--latex", action="store_true", help="Print LaTeX-ready table")
    parser.add_argument("--test", action="store_true", help="Run tests")
    args = parser.parse_args()

    file_path = Path(__file__).parent / f"{args.file}.py"
    benchmarks = load_benchmark_file(file_path)

    if args.methods:
        benchmarks = {k: v for k, v in benchmarks.items() if k in args.methods}

    if args.test:
        print(f"\n=== Testing methods {args.file} ===")

        for name, config in tqdm(benchmarks.items()):
            method, method_args, test_output = config["method"], config["args"], config["expected"]
            try:
                test_output(method, method_args)
            except AssertionError as e:
                print(f"Test failed for {name} : {e}")

    results = []

    print(f"\n=== Benchmarking {args.file} ===")

    for name, config in benchmarks.items():
        method, method_args = config["method"], config["args"]
        print(f"Running {name}...")
        duration = benchmark(method, *method_args, iterations=args.iterations)

        # Format duration to appropriate time unit
        def format_time(value):
            if value < 1e-6:
                return f"{value * 1e9:.2f} ns"
            elif value < 1e-3:
                return f"{value * 1e6:.2f} µs"
            elif value < 1:
                return f"{value * 1e3:.2f} ms"
            else:
                return f"{value:.4f} s"

        duration_str = format_time(duration)
        per_call_raw = duration / args.iterations
        per_call_str = format_time(per_call_raw)

        calls_per_sec = args.iterations / duration
        if calls_per_sec >= 1e9:
            calls_per_sec_str = f"{calls_per_sec/1e9:.2f} G/s"
        elif calls_per_sec >= 1e6:
            calls_per_sec_str = f"{calls_per_sec/1e6:.2f} M/s"
        elif calls_per_sec >= 1e3:
            calls_per_sec_str = f"{calls_per_sec/1e3:.2f} k/s"
        else:
            calls_per_sec_str = f"{calls_per_sec:.2f} /s"

        results.append({
            "name": name,
            "sorting_time": duration,
            "total_time": duration_str,
            "per_call": per_call_str,
            "calls_per_sec": calls_per_sec_str
        })

    # Sort by fastest (highest calls/sec)
    results.sort(key=lambda x: x["sorting_time"])

    # Build table
    table = [
        [r["name"], r['total_time'], r['per_call'], r['calls_per_sec']]
        for r in results
    ]
    headers = ["Method", "Total Time", "Time per Call", "Calls/sec"]

    print("\n=== Results (sorted by speed) ===")
    print(tabulate(table, headers=headers, tablefmt="fancy_grid"))

    if args.latex:
        print("\n=== LaTeX Table ===")
        table = [[str(cell).replace("_", "\\_") for cell in row] for row in table]
        latex_table = tabulate(table, headers=headers, tablefmt="latex_raw")
        print(latex_table)