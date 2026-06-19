"""Online store latency benchmark.

Generates the seed-42 dataset (509 accounts, 30 032 events), materializes the online
store, then runs 500 single-account lookup() calls and reports p50 / p95 latencies.

Usage:
    uv run python benchmarks/bench_online_store.py

The script exits with a non-zero status if p95 exceeds the declared threshold.
"""

from __future__ import annotations

import random
import sys
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

# Ensure the src package is importable when run from repo root.
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from fraud_feature_store.generator import GeneratorConfig, generate_stream
from fraud_feature_store.landing import write_transactions_parquet
from fraud_feature_store.online_store import lookup, materialize

# The published latency threshold for p95 single-account lookup.
P95_THRESHOLD_SECONDS = 0.025  # 25 ms — generous for CI environments

N_LOOKUPS = 500
BENCHMARK_SEED = 42
AS_OF = datetime(2026, 1, 30, 20, 0, 0, tzinfo=UTC)


def main() -> None:
    rng = random.Random(BENCHMARK_SEED)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        txn_path = tmp / "transactions.parquet"
        store_path = tmp / "online_store.duckdb"

        print("Generating seed-42 dataset …")
        t0 = perf_counter()
        config = GeneratorConfig(seed=BENCHMARK_SEED)
        stream = generate_stream(config)
        write_transactions_parquet(stream.transactions, txn_path)
        gen_ms = (perf_counter() - t0) * 1000
        n_txn = len(stream.transactions)
        account_ids = list({t.origin_account_id for t in stream.transactions})
        n_accounts = len(account_ids)
        print(f"  Generated {n_txn:,} transactions, {n_accounts} accounts ({gen_ms:.0f} ms)")

        print("Materializing online store …")
        t1 = perf_counter()
        materialize(txn_path, store_path, as_of=AS_OF)
        mat_ms = (perf_counter() - t1) * 1000
        print(f"  Materialized {n_accounts} accounts in {mat_ms:.0f} ms")

        print(f"Running {N_LOOKUPS} lookup() calls …")
        lookup_ids = [rng.choice(account_ids) for _ in range(N_LOOKUPS)]
        latencies: list[float] = []
        for account_id in lookup_ids:
            t2 = perf_counter()
            result = lookup(account_id, store_path)
            elapsed = perf_counter() - t2
            latencies.append(elapsed)
            assert result is not None, f"lookup returned None for {account_id!r}"

        latencies.sort()
        p50 = latencies[int(N_LOOKUPS * 0.50)]
        p95 = latencies[int(N_LOOKUPS * 0.95)]
        p50_ms = p50 * 1000
        p95_ms = p95 * 1000

        print()
        print("=== Online store lookup latency ===")
        print(f"  Accounts in store : {n_accounts}")
        print(f"  Lookup calls      : {N_LOOKUPS}")
        print(f"  p50               : {p50_ms:.2f} ms")
        print(f"  p95               : {p95_ms:.2f} ms")
        print(f"  p95 threshold     : {P95_THRESHOLD_SECONDS * 1000:.0f} ms")

        if p95 > P95_THRESHOLD_SECONDS:
            print(
                f"  FAIL: p95 {p95_ms:.2f} ms exceeds threshold "
                f"{P95_THRESHOLD_SECONDS * 1000:.0f} ms",
                file=sys.stderr,
            )
            sys.exit(1)
        else:
            print(f"  PASS: p95 {p95_ms:.2f} ms is within threshold")


if __name__ == "__main__":
    main()
