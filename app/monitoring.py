import logging
import time
from collections import Counter
from dataclasses import dataclass, field
from fastapi import Request


@dataclass
class MetricsStore:
    request_count: int = 0
    path_counter: Counter = field(default_factory=Counter)
    status_counter: Counter = field(default_factory=Counter)
    latencies_ms: list[float] = field(default_factory=list)

    def snapshot(self) -> dict:
        avg_latency = (
            sum(self.latencies_ms) / len(self.latencies_ms) if self.latencies_ms else 0.0
        )
        p95_latency = 0.0
        if self.latencies_ms:
            ordered = sorted(self.latencies_ms)
            idx = int(0.95 * (len(ordered) - 1))
            p95_latency = ordered[idx]

        return {
            "request_count": self.request_count,
            "by_path": dict(self.path_counter),
            "by_status": dict(self.status_counter),
            "avg_latency_ms": round(avg_latency, 2),
            "p95_latency_ms": round(p95_latency, 2),
        }


metrics_store = MetricsStore()
logger = logging.getLogger("hypertension_api")


async def monitoring_middleware(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - start) * 1000

    metrics_store.request_count += 1
    metrics_store.path_counter[request.url.path] += 1
    metrics_store.status_counter[str(response.status_code)] += 1
    metrics_store.latencies_ms.append(elapsed_ms)

    if len(metrics_store.latencies_ms) > 1000:
        metrics_store.latencies_ms = metrics_store.latencies_ms[-1000:]

    # Monitoreo en terminal cada 10 requests
    if metrics_store.request_count % 10 == 0:
        snap = metrics_store.snapshot()
        logger.info(
            "[monitoring] requests=%s avg_latency_ms=%s p95_latency_ms=%s by_status=%s",
            snap["request_count"],
            snap["avg_latency_ms"],
            snap["p95_latency_ms"],
            snap["by_status"],
        )

    return response
