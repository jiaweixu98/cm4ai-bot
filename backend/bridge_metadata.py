"""Bounded caches for public Graph metadata, with explicit outage semantics."""
from collections import OrderedDict
from copy import deepcopy
import json
import threading
import time
from urllib import error, parse, request

_NOT_FOUND = object()


class BridgeMetadataUnavailable(RuntimeError):
    """The Graph service did not return authoritative metadata."""


class MetadataCache:
    def __init__(self, *, ttl=60.0, max_entries=512, max_bytes=16 * 1024 * 1024,
                 clock=time.monotonic):
        self.ttl, self.max_entries, self.max_bytes = ttl, max_entries, max_bytes
        self.clock = clock
        self._entries = OrderedDict()
        self._bytes = 0
        self._lock = threading.Lock()

    def _remove(self, key):
        _, _, size = self._entries.pop(key)
        self._bytes -= size

    def _expire(self, now):
        for key, (expires, _, _) in list(self._entries.items()):
            if expires <= now:
                self._remove(key)

    def get(self, key):
        with self._lock:
            self._expire(self.clock())
            item = self._entries.get(str(key))
            if item is None:
                return ...
            self._entries.move_to_end(str(key))
            # Callers must not mutate metadata shared with another request.
            return deepcopy(item[1])

    def put(self, key, value):
        key = str(key)
        cached = deepcopy(value)
        size = len(key.encode('utf-8')) + len(json.dumps(cached, ensure_ascii=False).encode('utf-8'))
        with self._lock:
            now = self.clock()
            self._expire(now)
            if key in self._entries:
                self._remove(key)
            if size > self.max_bytes or self.max_entries < 1:
                return value
            while self._entries and (len(self._entries) >= self.max_entries or self._bytes + size > self.max_bytes):
                self._remove(next(iter(self._entries)))
            self._entries[key] = (now + self.ttl, cached, size)
            self._bytes += size
        return value


class BridgeMetadataClient:
    def __init__(self, catalog_url, collaborators_url):
        self.catalog_url = catalog_url.rstrip('/')
        self.collaborators_url = collaborators_url.rstrip('/')
        self.authors = MetadataCache()
        self.collaborators = MetadataCache()

    @staticmethod
    def _read(url):
        req = request.Request(url, headers={'Accept': 'application/json'}, method='GET')
        try:
            with request.urlopen(req, timeout=6) as response:
                return json.loads(response.read().decode('utf-8'))
        except error.HTTPError as exc:
            status = exc.code
            exc.close()
            if status == 404:
                return _NOT_FOUND
            raise BridgeMetadataUnavailable('Graph metadata is temporarily unavailable') from None
        except (OSError, ValueError, UnicodeError):
            raise BridgeMetadataUnavailable('Graph metadata is temporarily unavailable') from None

    def author(self, author_id, *, fresh=False):
        cached = ... if fresh else self.authors.get(author_id)
        if cached is not ...:
            return cached
        payload = self._read(f'{self.catalog_url}/authors/{parse.quote(str(author_id), safe="")}')
        if payload is _NOT_FOUND:
            return self.authors.put(author_id, None)
        if not isinstance(payload, dict) or not isinstance(payload.get('fullName'), str) or not payload['fullName'].strip():
            raise BridgeMetadataUnavailable('Graph author metadata is temporarily unavailable')
        # Only a confirmed 404 is cached as absence. Outages are retried next time.
        return self.authors.put(author_id, payload)

    def direct_collaborators(self, author_id):
        cached = self.collaborators.get(author_id)
        if cached is not ...:
            return cached
        payload = self._read(f'{self.collaborators_url}/{parse.quote(str(author_id), safe="")}')
        if payload is _NOT_FOUND:
            return self.collaborators.put(author_id, [])
        if not isinstance(payload, dict) or not isinstance(payload.get('collaborators'), list):
            raise BridgeMetadataUnavailable('Graph collaborators are temporarily unavailable')
        if any(not str(value).lstrip('-').isdigit() for value in payload['collaborators']):
            raise BridgeMetadataUnavailable('Graph collaborators are temporarily unavailable')
        ids = [str(value) for value in payload['collaborators']]
        return self.collaborators.put(author_id, ids)
