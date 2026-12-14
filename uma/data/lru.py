from collections import OrderedDict
from functools import wraps
from typing import Any, Callable, Dict, Hashable, Tuple


def _freeze_for_key(value: Any) -> Hashable:
    if isinstance(value, dict):
        return tuple((k, _freeze_for_key(v)) for k, v in sorted(value.items()))
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_for_key(v) for v in value)
    if isinstance(value, set):
        return tuple(sorted(_freeze_for_key(v) for v in value))
    return value


def _make_cache_key(args: Tuple[Any, ...], kwargs: Dict[str, Any]) -> Hashable:
    frozen_args = tuple(_freeze_for_key(arg) for arg in args)
    if not kwargs:
        return frozen_args
    frozen_kwargs = tuple(
        (key, _freeze_for_key(value))
        for key, value in sorted(kwargs.items())
    )
    return frozen_args, frozen_kwargs


def worker_lru_cache(maxsize: int = 64) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
    maxsize = max(0, int(maxsize))

    def decorator(func: Callable[..., Any]) -> Callable[..., Any]:
        cache: "OrderedDict[Hashable, Any]" = OrderedDict()

        @wraps(func)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if maxsize == 0:
                return func(*args, **kwargs)

            cache_key = _make_cache_key(args, kwargs)
            if cache_key in cache:
                cache.move_to_end(cache_key)
                return cache[cache_key]

            result = func(*args, **kwargs)
            cache[cache_key] = result
            cache.move_to_end(cache_key)
            if len(cache) > maxsize:
                cache.popitem(last=False)
            return result

        def cache_clear() -> None:
            cache.clear()

        wrapped.cache_clear = cache_clear  # type: ignore[attr-defined]
        wrapped.cache_size = lambda: len(cache)  # type: ignore[attr-defined]
        return wrapped

    return decorator
