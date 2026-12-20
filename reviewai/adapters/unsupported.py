from .base import Adapter


class ImportOnly(Adapter):
    """A recognised platform without a collector: the UI offers a file upload instead of starting a job."""

    def __init__(self, key, name, hosts, reason):
        self.key, self.name, self.hosts, self.reason = key, name, tuple(hosts), reason
        self.mode = 'import'
