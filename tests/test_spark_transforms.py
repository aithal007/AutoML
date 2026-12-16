"""Unit tests for Spark Structured Streaming schema contracts and transformations."""

from __future__ import annotations

import json
import os
import sys

import pytest

from personalization.streaming.spark_streaming_pipeline import (
    CATEGORIES,
    RAW_EVENT_SCHEMA,
    build_item_window_features,
    build_user_window_features,
    parse_and_validate_events,
)


def test_raw_event_schema_fields():
    field_names = [f.name for f in RAW_EVENT_SCHEMA.fields]
    assert field_names == [
        "event_id",
        "user_id",
        "item_id",
        "category",
        "event_type",
        "dwell_time_ms",
        "device_tier",
        "network_type",
        "hour_of_day",
        "position",
        "timestamp_ms",
    ]
    assert len(CATEGORIES) == 8


@pytest.mark.skipif(
    sys.platform == "win32" and not os.environ.get("HADOOP_HOME"),
    reason="Local Spark JVM on Windows requires HADOOP_HOME/winutils.exe (runs in Docker Linux).",
)
def test_parse_and_window_features():
    from pyspark.sql import SparkSession

    os.environ["PYSPARK_PYTHON"] = sys.executable
    os.environ["PYSPARK_DRIVER_PYTHON"] = sys.executable
    spark = (
        SparkSession.builder.master("local[1]")
        .appName("TestPersonalizationTransforms")
        .config("spark.ui.enabled", "false")
        .config("spark.sql.shuffle.partitions", "2")
        .getOrCreate()
    )
    try:
        rows = [
            (
                json.dumps(
                    {
                        "event_id": "e1",
                        "user_id": "u_000001",
                        "item_id": "item_0001",
                        "category": "tech",
                        "event_type": "impression",
                        "dwell_time_ms": 500,
                        "device_tier": 1,
                        "network_type": 2,
                        "hour_of_day": 9,
                        "position": 0,
                        "timestamp_ms": 1780000000000,
                    }
                ),
            ),
            (
                json.dumps(
                    {
                        "event_id": "e2",
                        "user_id": "u_000001",
                        "item_id": "item_0001",
                        "category": "tech",
                        "event_type": "click",
                        "dwell_time_ms": 4500,
                        "device_tier": 1,
                        "network_type": 2,
                        "hour_of_day": 9,
                        "position": 0,
                        "timestamp_ms": 1780000005000,
                    }
                ),
            ),
            ("malformed-json-payload",),
        ]
        raw_df = spark.createDataFrame(rows, ["value"])
        valid_df, dlq_df = parse_and_validate_events(raw_df)

        assert valid_df.count() == 2
        assert dlq_df.count() == 1

        user_df = build_user_window_features(valid_df)
        item_df = build_item_window_features(valid_df)

        assert len(user_df.collect()) >= 1
        assert len(item_df.collect()) >= 1
    finally:
        spark.stop()
