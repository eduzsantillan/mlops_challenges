import time
from collections import defaultdict, deque
from fastapi import Depends, Header, HTTPException, Request, status
from app.config import get_settings


REQUEST_WINDOW_SECONDS = 60


class RateLimiter:
    def __init__(self) -> None:
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def check(self, key: str, limit: int) -> None:
        now = time.time()
        window_start = now - REQUEST_WINDOW_SECONDS
        queue = self._hits[key]

        while queue and queue[0] < window_start:
            queue.popleft()

        if len(queue) >= limit:
            raise HTTPException(
                status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                detail="Rate limit excedido. Intenta en 1 minuto.",
            )

        queue.append(now)


rate_limiter = RateLimiter()


def validate_api_key(x_api_key: str = Header(default="")) -> None:
    settings = get_settings()
    if not x_api_key or x_api_key != settings.api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="API key inválida",
        )


def enforce_rate_limit(request: Request, _: None = Depends(validate_api_key)) -> None:
    settings = get_settings()
    client_ip = request.client.host if request.client else "unknown"
    api_key = request.headers.get("x-api-key", "unknown")
    composite_key = f"{api_key}:{client_ip}"
    rate_limiter.check(composite_key, settings.rate_limit_per_minute)
