class RequestError(ValueError):
    """The request or event is invalid (exit code 2, or a per-event rejection)."""


class Unavailable(RuntimeError):
    """The provider cannot serve now: store locked, missing extension, unopenable store (exit code 3)."""
