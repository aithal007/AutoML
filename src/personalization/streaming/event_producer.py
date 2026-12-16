"""High-throughput Kafka event producer and lock-screen stream simulator."""

from __future__ import annotations

import argparse
import json
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Optional

import numpy as np
import orjson

from personalization.config import settings
from personalization.schemas import ContentCategory, EventType

CATEGORIES: List[str] = [c.value for c in ContentCategory]


@dataclass
class ProducerMetrics:
    """Throughput and delivery statistics from a producer run."""

    events_generated: int
    events_delivered: int
    events_failed: int
    elapsed_seconds: float
    throughput_events_per_sec: float


def generate_event_batch(
    batch_size: int,
    num_users: int = 10_000,
    num_items: int = 500,
    seed: Optional[int] = None,
    base_ts_ms: Optional[int] = None,
) -> List[bytes]:
    """Generate a vectorized batch of serialized JSON lock-screen interaction events.

    Uses Zipfian-like item popularity and user cluster affinity so downstream
    K-Means + PyTorch models learn realistic multi-modal engagement patterns.
    """
    rng = np.random.default_rng(seed)
    ts_now = base_ts_ms or int(time.time() * 1000)

    user_indices = rng.integers(0, num_users, size=batch_size)
    # Skewed item popularity (popular breaking news/content gets more traffic)
    raw_ranks = rng.zipf(a=1.4, size=batch_size)
    item_indices = (raw_ranks - 1) % num_items
    cat_indices = item_indices % len(CATEGORIES)

    # Event type distribution: ~78% impression, ~13% click, ~5% dwell, ~3% dismiss, ~1% share
    event_probs = np.array([0.78, 0.13, 0.05, 0.03, 0.01])
    event_types = np.array(
        [
            EventType.IMPRESSION.value,
            EventType.CLICK.value,
            EventType.DWELL.value,
            EventType.DISMISS.value,
            EventType.SHARE.value,
        ]
    )
    ev_choices = rng.choice(len(event_types), size=batch_size, p=event_probs)

    device_tiers = rng.choice([0, 1, 2], size=batch_size, p=[0.2, 0.55, 0.25])
    network_types = rng.choice([0, 1, 2], size=batch_size, p=[0.1, 0.45, 0.45])
    hours = rng.integers(0, 24, size=batch_size)
    positions = rng.integers(0, 10, size=batch_size)
    dwell_times = np.where(
        ev_choices == 1,
        rng.integers(1800, 15000, size=batch_size),
        np.where(
            ev_choices == 2,
            rng.integers(2500, 25000, size=batch_size),
            rng.integers(100, 1200, size=batch_size),
        ),
    )
    ts_offsets = rng.integers(0, 1000, size=batch_size)
    dumps = orjson.dumps
    batch_prefix = uuid.uuid4().hex[:24]

    payloads: List[bytes] = [
        dumps(
            {
                "event_id": f"{batch_prefix}{i:08x}",
                "user_id": f"u_{int(user_indices[i]):06d}",
                "item_id": f"item_{int(item_indices[i]):04d}",
                "category": CATEGORIES[int(cat_indices[i])],
                "event_type": str(event_types[int(ev_choices[i])]),
                "dwell_time_ms": int(dwell_times[i]),
                "device_tier": int(device_tiers[i]),
                "network_type": int(network_types[i]),
                "hour_of_day": int(hours[i]),
                "position": int(positions[i]),
                "timestamp_ms": ts_now + int(ts_offsets[i]),
            }
        )
        for i in range(batch_size)
    ]
    return payloads


class KafkaEventProducer:
    """Fault-tolerant, high-throughput Kafka producer with batching and LZ4 compression."""

    def __init__(
        self,
        bootstrap_servers: str = settings.kafka_bootstrap_servers,
        topic: str = settings.kafka_events_topic,
        producer_factory: Optional[Callable[[Dict[str, object]], object]] = None,
    ) -> None:
        self.bootstrap_servers = bootstrap_servers
        self.topic = topic
        self._delivered = 0
        self._failed = 0

        conf: Dict[str, object] = {
            "bootstrap.servers": bootstrap_servers,
            "acks": "1",
            "linger.ms": 10,
            "batch.size": 262_144,  # 256 KB batches for 50K+ events/sec
            "compression.type": "lz4",
            "queue.buffering.max.messages": 500_000,
            "queue.buffering.max.kbytes": 524_288,
            "retries": 5,
            "retry.backoff.ms": 50,
        }
        if producer_factory is not None:
            self._producer = producer_factory(conf)
        else:
            from confluent_kafka import Producer

            self._producer = Producer(conf)

    def _delivery_report(self, err: Optional[object], _msg: object) -> None:
        if err is not None:
            self._failed += 1
        else:
            self._delivered += 1

    def publish_batch(self, payloads: Iterable[bytes]) -> int:
        """Publish an iterable of pre-serialized JSON payloads with backpressure handling."""
        count = 0
        for raw in payloads:
            while True:
                try:
                    self._producer.produce(
                        topic=self.topic,
                        value=raw,
                        on_delivery=self._delivery_report,
                    )
                    count += 1
                    break
                except BufferError:
                    self._producer.poll(0.01)
            if count % 2048 == 0:
                self._producer.poll(0)
        self._producer.flush(10.0)
        return count

    def stream_benchmark(
        self,
        total_events: int = 100_000,
        batch_size: int = 5_000,
        num_users: int = 10_000,
        num_items: int = 500,
    ) -> ProducerMetrics:
        """Generate and stream events as fast as possible to measure throughput."""
        self._delivered = 0
        self._failed = 0
        start = time.perf_counter()
        generated = 0
        while generated < total_events:
            n = min(batch_size, total_events - generated)
            batch = generate_event_batch(n, num_users=num_users, num_items=num_items)
            self.publish_batch(batch)
            generated += n
        elapsed = max(time.perf_counter() - start, 1e-6)
        return ProducerMetrics(
            events_generated=generated,
            events_delivered=self._delivered,
            events_failed=self._failed,
            elapsed_seconds=round(elapsed, 4),
            throughput_events_per_sec=round(generated / elapsed, 2),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Lock-screen Kafka event producer")
    parser.add_argument("--events", type=int, default=100_000)
    parser.add_argument("--batch-size", type=int, default=5_000)
    parser.add_argument("--bootstrap", type=str, default=settings.kafka_bootstrap_servers)
    parser.add_argument("--topic", type=str, default=settings.kafka_events_topic)
    args = parser.parse_args()

    producer = KafkaEventProducer(bootstrap_servers=args.bootstrap, topic=args.topic)
    metrics = producer.stream_benchmark(total_events=args.events, batch_size=args.batch_size)
    print(json.dumps(metrics.__dict__, indent=2))


if __name__ == "__main__":
    main()
