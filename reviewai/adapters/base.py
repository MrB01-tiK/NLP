"""Common adapter interface. A platform is added by writing one module and listing it in __init__.py."""
from dataclasses import dataclass, field


class SourceError(Exception):
    def __init__(self, message, retryable=False):
        super().__init__(message)
        self.retryable = retryable


@dataclass
class Collection:
    """Mutable state of one collection run; the worker reads `info` and `metadata` afterwards."""
    limit: int
    info: dict = field(default_factory=lambda: {'received': 0, 'complete': False})
    metadata: dict = field(default_factory=dict)
    client: object = None      # injected httpx client; tests use MockTransport
    resolver: object = None    # injected DNS check; None means the real public-address check

    @property
    def full(self):
        return self.info['received'] >= self.limit

    def mark_limit(self):
        self.info['limit_reached'] = True


class Adapter:
    """Subclasses set the class attributes and override identify / collect.

    mode='api'    : reviews can be collected from an official API (see collect).
    mode='import' : the platform is recognised but only a file upload is offered.
    """
    key = ''
    name = ''
    hosts = ()
    mode = 'import'
    kind = 'review'                  # value passed to the analyzer: 'review' or 'comment'
    requires_key = None              # name of a Settings attribute that must be set, or None
    reason = 'Площадка пока не поддерживается. Загрузите файл CSV, JSON или TXT.'

    def identify(self, parts):
        """Return the platform identifier (for example an app id) from the parsed URL, or raise ValueError."""
        raise ValueError(self.reason)

    def canonical(self, identifier):
        raise NotImplementedError

    def title_hint(self, parts):
        """A human title taken from the URL itself (for example a game slug), or None."""
        return None

    async def collect(self, identifier, ctx, settings):
        """Yield lists of normalized rows: external_id, text, author, rating, likes, published, parent_id."""
        raise NotImplementedError
        yield  # pragma: no cover
