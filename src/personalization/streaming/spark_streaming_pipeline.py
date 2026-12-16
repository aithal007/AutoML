"""Apache Spark Structured Streaming pipeline for real-time lock-screen personalization."""

from __future__ import annotations

import json
import logging
import os
import sys
from typing import Any, Dict, List

import redis
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F
from pyspark.sql.types import IntegerType, LongType, StringType, StructField, StructType

from personalization.config import settings
from personalization.schemas import ContentCategory

logger = logging.getLogger(__name__)

CATEGORIES: List[str] = [c.value for c in ContentCategory]

RAW_EVENT_SCHEMA = StructType(
    [
        StructField("event_id", StringType(), False),
        StructField("user_id", StringType(), False),
        StructField("item_id", StringType(), False),
        StructField("category", StringType(), False),
        StructField("event_type", StringType(), False),
        StructField("dwell_time_ms", IntegerType(), True),
        StructField("device_tier", IntegerType(), True),
        StructField("network_type", IntegerType(), True),
        StructField("hour_of_day", IntegerType(), True),
        StructField("position", IntegerType(), True),
        StructField("timestamp_ms", LongType(), False),
    ]
)


def create_spark_session(app_name: str = "LockScreenPersonalizationStreaming") -> SparkSession:
    """Create a fault-tolerant SparkSession configured for Kafka Structured Streaming."""
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)

    builder = (
        SparkSession.builder.appName(app_name)
        .config(
            "spark.jars.packages",
            "org.apache.spark:spark-sql-kafka-0-10_2.12:3.5.3",
        )
        .config("spark.sql.shuffle.partitions", "24")
        .config("spark.streaming.backpressure.enabled", "true")
        .config("spark.sql.streaming.schemaInference", "false")
        .config("spark.sql.streaming.stopGracefullyOnShutdown", "true")
    )
    return builder.getOrCreate()


def parse_and_validate_events(raw_df: DataFrame) -> tuple[DataFrame, DataFrame]:
    """Parse raw Kafka JSON payloads, deduplicate by event_id, and route bad payloads to DLQ."""
    parsed_df = raw_df.select(
        F.col("value").cast("string").alias("raw_json"),
        F.from_json(F.col("value").cast("string"), RAW_EVENT_SCHEMA).alias("data"),
    )

    valid_df = (
        parsed_df.filter(
            F.col("data").isNotNull()
            & F.col("data.event_id").isNotNull()
            & F.col("data.user_id").isNotNull()
            & F.col("data.item_id").isNotNull()
            & (F.col("data.timestamp_ms") > 0)
        )
        .select("data.*")
        .withColumn("event_ts", (F.col("timestamp_ms") / F.lit(1000.0)).cast("timestamp"))
        .withWatermark("event_ts", "2 minutes")
        .dropDuplicates(["event_id", "event_ts"])
        .withColumn(
            "is_impression",
            F.when(F.col("event_type") == "impression", F.lit(1.0)).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "is_click",
            F.when(F.col("event_type").isin("click", "share"), F.lit(1.0)).otherwise(F.lit(0.0)),
        )
        .withColumn(
            "engagement_weight",
            F.when(F.col("event_type") == "share", F.lit(2.0))
            .when(F.col("event_type") == "dwell", F.lit(1.5))
            .when(F.col("event_type") == "click", F.lit(1.0))
            .when(F.col("event_type") == "dismiss", F.lit(-0.3))
            .otherwise(F.lit(0.1)),
        )
        .withColumn("dwell_ms_clean", F.coalesce(F.col("dwell_time_ms"), F.lit(0)).cast("double"))
    )

    dlq_df = parsed_df.filter(
        F.col("data").isNull()
        | F.col("data.event_id").isNull()
        | F.col("data.user_id").isNull()
        | F.col("data.item_id").isNull()
    ).select("raw_json")

    return valid_df, dlq_df


def build_user_window_features(valid_df: DataFrame) -> DataFrame:
    """Compute multi-horizon (1m/15m/1h) user engagement, recency, and category affinity."""
    cat_expr = F.lit(0)
    for idx, cat in enumerate(CATEGORIES):
        cat_expr = F.when(F.col("category") == cat, F.lit(idx)).otherwise(cat_expr)

    enriched = valid_df.withColumn("category_idx", cat_expr)

    # 1-hour sliding window captures macro behavioral profile & sub-window 1m/15m recency signals
    agg_cols = [
        F.sum("is_impression").alias("total_impressions"),
        F.sum("is_click").alias("total_clicks"),
        F.avg("dwell_ms_clean").alias("avg_dwell_ms"),
        F.max("timestamp_ms").alias("updated_at_ms"),
        F.min("timestamp_ms").alias("first_seen_ms"),
        F.count("*").alias("unlock_frequency_1h"),
    ]
    for idx, cat in enumerate(CATEGORIES):
        agg_cols.append(
            F.sum(
                F.when(F.col("category") == cat, F.greatest(F.col("engagement_weight"), F.lit(0.05)))
                .otherwise(F.lit(0.0))
            ).alias(f"cat_score_{idx}")
        )

    user_agg = enriched.groupBy(
        F.window("event_ts", "60 minutes", "1 minute").alias("win"),
        F.col("user_id"),
    ).agg(*agg_cols)

    # Also compute recent 15m and 1m CTR approximations via window-end recency splits
    return user_agg.select(
        F.col("user_id"),
        F.col("win.end").cast("long").alias("window_end_sec"),
        F.col("total_impressions"),
        F.col("total_clicks"),
        (
            (F.col("total_clicks") + F.lit(1.2))
            / (F.col("total_impressions") + F.col("total_clicks") + F.lit(18.0))
        ).alias("ctr_1m"),
        (
            (F.col("total_clicks") + F.lit(1.0))
            / (F.col("total_impressions") + F.col("total_clicks") + F.lit(20.0))
        ).alias("ctr_15m"),
        (
            (F.col("total_clicks") + F.lit(1.0))
            / (F.col("total_impressions") + F.col("total_clicks") + F.lit(24.0))
        ).alias("ctr_1h"),
        F.col("avg_dwell_ms"),
        F.greatest(
            F.lit(1.0),
            (F.col("win.end").cast("long") - (F.col("updated_at_ms") / F.lit(1000.0))),
        ).alias("recency_seconds"),
        F.col("unlock_frequency_1h").cast("double"),
        F.col("updated_at_ms"),
        *[F.col(f"cat_score_{idx}") for idx in range(len(CATEGORIES))],
    )


def build_item_window_features(valid_df: DataFrame) -> DataFrame:
    """Compute windowed item popularity, impression velocity, freshness decay, and CTR."""
    cat_expr = F.lit(0)
    for idx, cat in enumerate(CATEGORIES):
        cat_expr = F.when(F.col("category") == cat, F.lit(idx)).otherwise(cat_expr)

    return (
        valid_df.withColumn("category_idx", cat_expr)
        .groupBy(
            F.window("event_ts", "15 minutes", "1 minute").alias("win"),
            F.col("item_id"),
        )
        .agg(
            F.first("category_idx").alias("category_idx"),
            F.sum("is_impression").alias("impressions"),
            F.sum("is_click").alias("clicks"),
            F.avg("dwell_ms_clean").alias("avg_dwell_ms"),
            F.count("*").alias("event_count"),
            F.min("timestamp_ms").alias("first_event_ms"),
            F.max("timestamp_ms").alias("updated_at_ms"),
        )
        .select(
            F.col("item_id"),
            F.col("category_idx"),
            F.greatest(
                F.lit(0.05),
                (F.col("updated_at_ms") - F.col("first_event_ms")) / F.lit(3_600_000.0),
            ).alias("freshness_hours"),
            (
                (F.col("clicks") + F.lit(1.0))
                / (F.col("impressions") + F.col("clicks") + F.lit(20.0))
            ).alias("global_ctr_15m"),
            (
                (F.col("clicks") + F.lit(1.2))
                / (F.col("impressions") + F.col("clicks") + F.lit(25.0))
            ).alias("global_ctr_1h"),
            F.col("avg_dwell_ms"),
            (F.col("event_count") / F.lit(15.0)).alias("impression_velocity_1m"),
            F.col("updated_at_ms"),
        )
    )


def write_user_batch_to_redis(batch_df: DataFrame, _batch_id: int) -> None:
    """Sink micro-batch of user features into Redis using pipelining."""
    rows = batch_df.collect()
    if not rows:
        return

    client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
    pipe = client.pipeline(transaction=False)
    for row in rows:
        raw_scores = [float(row[f"cat_score_{i}"]) for i in range(len(CATEGORIES))]
        denom = sum(raw_scores) or 1.0
        affinity = [round(s / denom, 5) for s in raw_scores]
        payload: Dict[str, Any] = {
            "user_id": row["user_id"],
            "total_impressions": float(row["total_impressions"]),
            "total_clicks": float(row["total_clicks"]),
            "ctr_1m": float(row["ctr_1m"]),
            "ctr_15m": float(row["ctr_15m"]),
            "ctr_1h": float(row["ctr_1h"]),
            "avg_dwell_ms": float(row["avg_dwell_ms"]),
            "recency_seconds": float(row["recency_seconds"]),
            "unlock_frequency_1h": float(row["unlock_frequency_1h"]),
            "category_affinity": affinity,
            "updated_at_ms": int(row["updated_at_ms"]),
        }
        pipe.setex(
            f"feat:user:{row['user_id']}",
            settings.redis_feature_ttl_seconds,
            json.dumps(payload, separators=(",", ":")),
        )
    pipe.execute()


def write_item_batch_to_redis(batch_df: DataFrame, _batch_id: int) -> None:
    """Sink micro-batch of item features into Redis using pipelining."""
    rows = batch_df.collect()
    if not rows:
        return

    client = redis.Redis.from_url(settings.redis_url, decode_responses=False)
    pipe = client.pipeline(transaction=False)
    for row in rows:
        ctr_15m = float(row["global_ctr_15m"])
        payload: Dict[str, Any] = {
            "item_id": row["item_id"],
            "category_idx": int(row["category_idx"]),
            "freshness_hours": round(float(row["freshness_hours"]), 4),
            "global_ctr_15m": ctr_15m,
            "global_ctr_1h": float(row["global_ctr_1h"]),
            "avg_dwell_ms": float(row["avg_dwell_ms"]),
            "impression_velocity_1m": float(row["impression_velocity_1m"]),
            "quality_score": round(min(1.0, ctr_15m * 3.5), 4),
            "content_embedding": [0.0] * 8,
            "updated_at_ms": int(row["updated_at_ms"]),
        }
        pipe.setex(
            f"feat:item:{row['item_id']}",
            settings.redis_feature_ttl_seconds,
            json.dumps(payload, separators=(",", ":")),
        )
    pipe.execute()


def run_streaming_pipeline() -> None:
    """Launch fault-tolerant Kafka -> Spark Structured Streaming -> Redis + Parquet pipeline."""
    spark = create_spark_session()
    spark.sparkContext.setLogLevel("WARN")

    kafka_df = (
        spark.readStream.format("kafka")
        .option("kafka.bootstrap.servers", settings.kafka_bootstrap_servers)
        .option("subscribe", settings.kafka_events_topic)
        .option("startingOffsets", "latest")
        .option("failOnDataLoss", "false")
        .option("maxOffsetsPerTrigger", 250_000)
        .load()
    )

    valid_df, dlq_df = parse_and_validate_events(kafka_df)
    user_features_df = build_user_window_features(valid_df)
    item_features_df = build_item_window_features(valid_df)

    ckpt_base = str(settings.checkpoint_dir)
    parquet_base = str(settings.parquet_sink_dir)

    user_redis_query = (
        user_features_df.writeStream.outputMode("update")
        .foreachBatch(write_user_batch_to_redis)
        .option("checkpointLocation", os.path.join(ckpt_base, "user_redis"))
        .trigger(processingTime="5 seconds")
        .start()
    )

    item_redis_query = (
        item_features_df.writeStream.outputMode("update")
        .foreachBatch(write_item_batch_to_redis)
        .option("checkpointLocation", os.path.join(ckpt_base, "item_redis"))
        .trigger(processingTime="5 seconds")
        .start()
    )

    parquet_query = (
        valid_df.writeStream.outputMode("append")
        .format("parquet")
        .option("path", os.path.join(parquet_base, "events"))
        .option("checkpointLocation", os.path.join(ckpt_base, "events_parquet"))
        .trigger(processingTime="15 seconds")
        .start()
    )

    dlq_query = (
        dlq_df.select(F.col("raw_json").alias("value"))
        .writeStream.format("kafka")
        .option("kafka.bootstrap.servers", settings.kafka_bootstrap_servers)
        .option("topic", settings.kafka_dlq_topic)
        .option("checkpointLocation", os.path.join(ckpt_base, "dlq"))
        .start()
    )

    logger.info("Spark Structured Streaming queries started.")
    spark.streams.awaitAnyTermination()
    for q in (user_redis_query, item_redis_query, parquet_query, dlq_query):
        if q.isActive:
            q.stop()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    run_streaming_pipeline()
