"""Kafka topic provisioning utility for fault-tolerant multi-partition streaming."""

from __future__ import annotations

import logging
from typing import Dict

from personalization.config import settings

logger = logging.getLogger(__name__)


def ensure_topics(
    bootstrap_servers: str | None = None,
    events_partitions: int = 12,
    dlq_partitions: int = 4,
    replication_factor: int = 1,
) -> Dict[str, str]:
    """Create Kafka input and dead-letter topics if they do not exist."""
    from confluent_kafka.admin import AdminClient, NewTopic

    servers = bootstrap_servers or settings.kafka_bootstrap_servers
    admin = AdminClient({"bootstrap.servers": servers})
    metadata = admin.list_topics(timeout=10)
    existing = set(metadata.topics.keys())

    to_create = []
    if settings.kafka_events_topic not in existing:
        to_create.append(
            NewTopic(
                settings.kafka_events_topic,
                num_partitions=events_partitions,
                replication_factor=replication_factor,
                config={"compression.type": "lz4", "retention.ms": "86400000"},
            )
        )
    if settings.kafka_dlq_topic not in existing:
        to_create.append(
            NewTopic(
                settings.kafka_dlq_topic,
                num_partitions=dlq_partitions,
                replication_factor=replication_factor,
                config={"retention.ms": "604800000"},
            )
        )

    statuses: Dict[str, str] = {
        settings.kafka_events_topic: "exists",
        settings.kafka_dlq_topic: "exists",
    }
    if to_create:
        futures = admin.create_topics(to_create)
        for topic_name, fut in futures.items():
            try:
                fut.result()
                statuses[topic_name] = "created"
            except Exception as exc:  # pragma: no cover - broker dependent
                logger.warning("Topic %s creation note: %s", topic_name, exc)
                statuses[topic_name] = f"error: {exc}"
    return statuses


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print(ensure_topics())
