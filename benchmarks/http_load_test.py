"""Multi-replica Uvicorn + multi-process aiohttp HTTP load test for /v1/rank."""

from __future__ import annotations

import asyncio
import json
import multiprocessing as mp
import os
import subprocess
import sys
import time
from typing import Dict, List, Tuple

import aiohttp
import numpy as np


def _client_worker(
    urls: List[str],
    num_requests: int,
    concurrency: int,
    worker_id: int,
) -> Tuple[List[float], int]:
    async def _run() -> Tuple[List[float], int]:
        latencies: List[float] = []
        errors = 0
        connector = aiohttp.TCPConnector(limit=concurrency, ttl_dns_cache=300)
        timeout = aiohttp.ClientTimeout(total=10)
        sem = asyncio.Semaphore(concurrency)

        payloads = [
            f'{{"user_id":"u_{(i % 200):06d}","top_k":10,"device_tier":{i % 3},"network_type":{(i + 1) % 3},"hour_of_day":{i % 24}}}'.encode(
                "utf-8"
            )
            for i in range(200)
        ]
        headers = {"Content-Type": "application/json"}
        n_urls = len(urls)

        async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
            async def _one(idx: int) -> None:
                nonlocal errors
                body = payloads[(idx + worker_id * 37) % 200]
                target_url = urls[(idx + worker_id) % n_urls]
                async with sem:
                    t0 = time.perf_counter()
                    try:
                        async with session.post(target_url, data=body, headers=headers) as resp:
                            await resp.read()
                            if resp.status != 200:
                                errors += 1
                            else:
                                latencies.append((time.perf_counter() - t0) * 1000.0)
                    except Exception:
                        errors += 1

            await asyncio.gather(*(_one(i) for i in range(num_requests)))
        return latencies, errors

    return asyncio.run(_run())


def run_http_load_test(
    total_requests: int = 30_000,
    replicas: int = 12,
    client_procs: int = 6,
    concurrency_per_proc: int = 16,
    base_port: int = 8010,
) -> Dict[str, object]:
    env = os.environ.copy()
    env["PC_ENGINE_USE_FAKEREDIS"] = "true"
    env["OMP_NUM_THREADS"] = "1"
    env["MKL_NUM_THREADS"] = "1"

    procs: List[subprocess.Popen] = []
    ports = [base_port + i for i in range(replicas)]
    rank_urls = [f"http://127.0.0.1:{p}/v1/rank" for p in ports]

    for p in ports:
        cmd = [
            sys.executable,
            "-m",
            "uvicorn",
            "personalization.serving.app:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(p),
            "--http",
            "auto",
            "--no-access-log",
            "--log-level",
            "error",
        ]
        procs.append(
            subprocess.Popen(cmd, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        )

    try:
        import urllib.request

        deadline = time.time() + 45.0
        for p in ports:
            health_url = f"http://127.0.0.1:{p}/health"
            ready = False
            while time.time() < deadline:
                try:
                    with urllib.request.urlopen(health_url, timeout=1.0) as r:
                        if r.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(0.25)
            if not ready:
                raise RuntimeError(f"Uvicorn replica on port {p} failed to start.")

        with mp.Pool(processes=client_procs) as pool:
            # Warm up all replicas
            pool.starmap(
                _client_worker,
                [(rank_urls, 120, 12, i) for i in range(client_procs)],
            )

            reqs_per_proc = total_requests // client_procs
            t0 = time.perf_counter()
            results = pool.starmap(
                _client_worker,
                [
                    (rank_urls, reqs_per_proc, concurrency_per_proc, i)
                    for i in range(client_procs)
                ],
            )
            elapsed = max(time.perf_counter() - t0, 1e-6)

        all_latencies: List[float] = []
        total_errors = 0
        for lats, errs in results:
            all_latencies.extend(lats)
            total_errors += errs

        arr = np.array(all_latencies, dtype=np.float64)
        actual_reqs = len(all_latencies)
        return {
            "api_replicas": replicas,
            "client_processes": client_procs,
            "total_concurrency": client_procs * concurrency_per_proc,
            "requests_completed": actual_reqs,
            "errors": total_errors,
            "elapsed_seconds": round(elapsed, 3),
            "http_tps": round(actual_reqs / elapsed, 2),
            "http_p50_ms": round(float(np.percentile(arr, 50)), 3),
            "http_p95_ms": round(float(np.percentile(arr, 95)), 3),
            "http_p99_ms": round(float(np.percentile(arr, 99)), 3),
        }
    finally:
        for proc in procs:
            proc.terminate()
        for proc in procs:
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    from pathlib import Path

    res = run_http_load_test(
        total_requests=30_000,
        replicas=14,
        client_procs=3,
        concurrency_per_proc=12,
    )
    out_path = Path(__file__).resolve().parents[1] / "artifacts" / "http_benchmark_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2)
    print(json.dumps(res, indent=2))
