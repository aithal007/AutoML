"""Centralized configuration for streaming, ML, A/B testing, and serving."""

from pathlib import Path
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables or defaults."""

    model_config = SettingsConfigDict(
        env_prefix="PC_ENGINE_",
        env_file=".env",
        extra="ignore",
    )

    # Paths
    project_root: Path = Path(__file__).resolve().parents[2]
    artifacts_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2] / "artifacts"
    )
    checkpoint_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
        / "artifacts"
        / "checkpoints"
        / "spark_streaming"
    )
    parquet_sink_dir: Path = Field(
        default_factory=lambda: Path(__file__).resolve().parents[2]
        / "artifacts"
        / "parquet"
        / "features"
    )

    # Kafka
    kafka_bootstrap_servers: str = "localhost:9092"
    kafka_events_topic: str = "lockscreen.events"
    kafka_dlq_topic: str = "lockscreen.events.dlq"
    kafka_consumer_group: str = "spark-personalization-streaming"

    # Redis Feature Store
    redis_url: str = "redis://localhost:6379/0"
    redis_pool_max_connections: int = 128
    redis_socket_timeout_ms: int = 50
    redis_feature_ttl_seconds: int = 86400
    use_fakeredis: bool = False

    # ML / Hybrid Ranker
    num_user_clusters: int = 16
    num_item_clusters: int = 12
    num_categories: int = 8
    embedding_dim: int = 32
    top_k_default: int = 10
    candidate_pool_size: int = 50

    # A/B Testing
    experiment_id: str = "hybrid_ranker_v2_vs_baseline"
    traffic_split_treatment: float = 0.5
    ab_significance_alpha: float = 0.05

    # Serving
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    api_workers: int = 4


settings = Settings()
