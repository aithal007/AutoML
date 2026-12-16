"""Distributed Redis feature store client with sub-5ms batch retrieval."""

from __future__ import annotations

import time
from typing import Dict, List, Optional, Sequence, Tuple

import orjson
import redis.asyncio as aioredis

from personalization.config import settings
from personalization.schemas import ItemOnlineFeatures, UserOnlineFeatures


class RedisFeatureStore:
    """Async Redis feature store supporting pipelined MGET and micro-caching."""

    def __init__(
        self,
        redis_url: Optional[str] = None,
        use_fakeredis: Optional[bool] = None,
        ttl_seconds: Optional[int] = None,
    ) -> None:
        self.redis_url = settings.redis_url if redis_url is None else redis_url
        self.use_fakeredis = (
            settings.use_fakeredis if use_fakeredis is None else use_fakeredis
        )
        self.ttl_seconds = (
            settings.redis_feature_ttl_seconds if ttl_seconds is None else ttl_seconds
        )
        self._client: Optional[aioredis.Redis] = None
        # Short-lived in-process hot cache for item features (refreshed every 5s)
        self._item_cache: Dict[str, Tuple[float, ItemOnlineFeatures]] = {}
        self._item_cache_ttl_s: float = 5.0

    async def connect(self) -> None:
        if self._client is not None:
            return
        if self.use_fakeredis:
            import fakeredis.aioredis

            self._client = fakeredis.aioredis.FakeRedis(decode_responses=False)
        else:
            self._client = aioredis.from_url(
                self.redis_url,
                max_connections=settings.redis_pool_max_connections,
                socket_timeout=settings.redis_socket_timeout_ms / 1000.0,
                socket_connect_timeout=1.0,
                decode_responses=False,
            )

    async def close(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None

    async def ping(self) -> bool:
        await self.connect()
        assert self._client is not None
        return bool(await self._client.ping())

    async def upsert_user(self, user: UserOnlineFeatures) -> None:
        await self.connect()
        assert self._client is not None
        await self._client.setex(
            f"feat:user:{user.user_id}",
            self.ttl_seconds,
            orjson.dumps(user.model_dump()),
        )

    async def upsert_items_batch(self, items: Sequence[ItemOnlineFeatures]) -> None:
        await self.connect()
        assert self._client is not None
        pipe = self._client.pipeline(transaction=False)
        now = time.monotonic()
        for item in items:
            pipe.setex(
                f"feat:item:{item.item_id}",
                self.ttl_seconds,
                orjson.dumps(item.model_dump()),
            )
            self._item_cache[item.item_id] = (now, item)
        await pipe.execute()

    async def upsert_users_batch(self, users: Sequence[UserOnlineFeatures]) -> None:
        await self.connect()
        assert self._client is not None
        pipe = self._client.pipeline(transaction=False)
        for user in users:
            pipe.setex(
                f"feat:user:{user.user_id}",
                self.ttl_seconds,
                orjson.dumps(user.model_dump()),
            )
        await pipe.execute()

    async def get_user_and_items(
        self,
        user_id: str,
        item_ids: Sequence[str],
    ) -> Tuple[UserOnlineFeatures, List[ItemOnlineFeatures], float]:
        """Fetch user and candidate item features via pipelined Redis MGET.

        Returns (user_features, item_features_list, fetch_latency_ms).
        """
        t0 = time.perf_counter()
        await self.connect()
        assert self._client is not None

        now = time.monotonic()
        missing_item_ids: List[str] = []
        cached_items: Dict[str, ItemOnlineFeatures] = {}
        for iid in item_ids:
            entry = self._item_cache.get(iid)
            if entry is not None and (now - entry[0]) < self._item_cache_ttl_s:
                cached_items[iid] = entry[1]
            else:
                missing_item_ids.append(iid)

        if not missing_item_ids:
            raw_user = await self._client.get(f"feat:user:{user_id}")
            raw_values = [raw_user]
        else:
            keys_to_fetch = [f"feat:user:{user_id}"] + [
                f"feat:item:{iid}" for iid in missing_item_ids
            ]
            raw_values = await self._client.mget(keys_to_fetch)

        raw_user = raw_values[0]
        if raw_user is not None:
            user_feat = UserOnlineFeatures.model_construct(**orjson.loads(raw_user))
        else:
            user_feat = UserOnlineFeatures.model_construct(user_id=user_id)

        for iid, raw_item in zip(missing_item_ids, raw_values[1:]):
            if raw_item is not None:
                parsed = ItemOnlineFeatures.model_construct(**orjson.loads(raw_item))
            else:
                parsed = ItemOnlineFeatures.model_construct(item_id=iid)
            cached_items[iid] = parsed
            self._item_cache[iid] = (now, parsed)

        ordered_items = [cached_items[iid] for iid in item_ids]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return user_feat, ordered_items, elapsed_ms
