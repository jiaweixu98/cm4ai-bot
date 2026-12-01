"""Conversation publication access for live curated authors and snapshot authors.

Negative author IDs belong to Graph's curated catalog. Their papers have stable
Graph row IDs, not OpenAlex work IDs, and do not imply indexed coauthor/vector data.
"""
import re
from bridge_metadata import BridgeMetadataUnavailable


def is_catalog_author(value):
    return bool(re.fullmatch(r'-[1-9]\d{0,18}', str(value or '')))


def is_author_id(value):
    return bool(re.fullmatch(r'-?[1-9]\d{0,18}', str(value or '')))


class ContextLibrary:
    def __init__(self, snapshot, catalog_lookup):
        self.snapshot = snapshot
        self.catalog_lookup = catalog_lookup
        self._catalogs = {}
        self.snapshot_version = getattr(snapshot, 'snapshot_version', '')

    def __getattr__(self, name):
        return getattr(self.snapshot, name)

    def canonical_author(self, author_id):
        if is_catalog_author(author_id):
            record = self.catalog(author_id) or {}
            target = str(record.get('id') or author_id)
            return target if is_catalog_author(target) else str(author_id)
        if self.snapshot is None:
            return str(author_id)
        return self.snapshot.canonical_author(author_id)

    def catalog(self, author_id):
        aid = str(author_id)
        if aid not in self._catalogs:
            self._catalogs[aid] = self.catalog_lookup(aid)
            record = self._catalogs[aid] or {}
            target = str(record.get('id') or '')
            if is_catalog_author(target):
                self._catalogs[target] = self._catalogs[aid]
        return self._catalogs[aid]

    def correction_revision(self):
        return self.snapshot.correction_revision() if self.snapshot is not None else 0

    def author_works(self, author_id):
        aid = self.canonical_author(author_id)
        if not is_catalog_author(aid):
            return self.snapshot.author_works(aid) if self.snapshot is not None else []
        record = self.catalog(aid) or {}
        papers = []
        for raw in record.get('papers') or []:
            row_id = str(raw.get('id') or '')
            title = str(raw.get('title') or '').strip()
            if not row_id.isdigit() or not title:
                continue
            papers.append({'work_id': f'catalog:{aid}:{row_id}', 'title': title,
                           'year': raw.get('year'), 'venue': raw.get('journal') or '',
                           'doi': raw.get('doi'), 'url': raw.get('url'), 'abstract': '',
                           'source': 'graph_catalog'})
        return papers

    def work(self, work_id):
        match = re.fullmatch(r'catalog:(-[1-9]\d{0,18}):(\d+)', str(work_id or ''))
        if match:
            return next((p for p in self.author_works(match[1]) if p['work_id'] == work_id), None)
        return self.snapshot.work(work_id) if self.snapshot is not None else None

    def publication_condition(self, author_id, affiliation='all', **kwargs):
        if not is_catalog_author(author_id):
            if self.snapshot is None:
                raise BridgeMetadataUnavailable('Publication catalog is temporarily unavailable')
            return self.snapshot.publication_condition(author_id, affiliation, **kwargs)
        if affiliation != 'all':
            raise ValueError('Affiliation filters are not available for curated catalog publications')
        return '', [], {'publication_mode':'curated_catalog','filter_options':[], 'effective_affiliation':'all'}

    def eligible_work_ids(self, author_id, affiliation='all'):
        if not is_catalog_author(author_id):
            return self.snapshot.eligible_work_ids(author_id,affiliation) if self.snapshot is not None else set()
        self.publication_condition(author_id,affiliation)
        return {p['work_id'] for p in self.author_works(author_id)}

    def owns(self, author_id, work_id):
        if is_catalog_author(author_id):
            return work_id in self.eligible_work_ids(author_id)
        return self.snapshot.owns(author_id, work_id) if self.snapshot is not None else False

    def publication_page(self, author_id, query='', offset=0, limit=20, affiliation='all'):
        if not is_catalog_author(author_id):
            if self.snapshot is None:
                raise BridgeMetadataUnavailable('Publication catalog is temporarily unavailable')
            return self.snapshot.publication_page(author_id,query,offset,limit,affiliation)
        _, _, policy = self.publication_condition(author_id,affiliation)
        papers = [p for p in self.author_works(author_id) if query.casefold() in p['title'].casefold()]
        return dict(author_id=self.canonical_author(author_id),papers=papers[offset:offset+limit],total=len(papers),
                    offset=offset,limit=limit,revision=0,snapshot_version=self.snapshot_version,**policy)

    def selected_publications(self, references, filters=()):
        selected, seen = [], set()
        affiliations = {self.canonical_author(f['author_id']):f.get('affiliation','all') for f in filters}
        for ref in references[:8]:
            aid = self.canonical_author(ref.get('author_id',''))
            if not is_catalog_author(aid):
                rows = self.snapshot.selected_publications([ref],filters) if self.snapshot is not None else []
            else:
                try:
                    allowed = self.eligible_work_ids(aid,affiliations.get(aid,'all'))
                except ValueError:
                    allowed = set()
                work_id = ref.get('work_id')
                row = self.work(work_id) if work_id in allowed else None
                rows = [{'author_id':aid,**row}] if row else []
            for row in rows:
                key = (row['author_id'],row['work_id'])
                if key not in seen:
                    selected.append(row); seen.add(key)
        return selected

    def matched_papers(self, author_id, question, limit=2):
        if not is_catalog_author(author_id):
            return self.snapshot.matched_papers(author_id,question,limit) if self.snapshot is not None else []
        terms = set(re.findall(r'\w+', question.casefold()))
        return sorted(self.author_works(author_id),key=lambda p:-len(terms & set(re.findall(r'\w+',p['title'].casefold()))))[:limit]
