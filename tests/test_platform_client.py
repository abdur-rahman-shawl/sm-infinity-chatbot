import asyncio

import httpx
import pytest

from app.adapters.platform_client import PlatformClient


def test_persist_retries_transport_failure_only_for_idempotent_graph_run(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def exercise() -> None:
        client = PlatformClient(base_url="http://platform.test", internal_secret="secret")
        attempts = 0

        async def eventually_succeeds(path: str, payload: dict[str, object]) -> dict[str, bool]:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise httpx.ReadTimeout("timed out")
            return {"persisted": True}

        monkeypatch.setattr(client, "_post", eventually_succeeds)
        assert await client.persist({"graphRunId": "run-id"}) == {"persisted": True}
        assert attempts == 2

        attempts = 0

        async def always_times_out(path: str, payload: dict[str, object]) -> dict[str, bool]:
            nonlocal attempts
            attempts += 1
            raise httpx.ReadTimeout("timed out")

        monkeypatch.setattr(client, "_post", always_times_out)
        with pytest.raises(httpx.ReadTimeout):
            await client.persist({})
        assert attempts == 1

    asyncio.run(exercise())
