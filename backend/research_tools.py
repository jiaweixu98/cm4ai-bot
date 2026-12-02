"""Runtime-independent, read-only research tools. Never loads an index on import."""

from dataclasses import dataclass, field
import hashlib
import inspect
import json
import os
import re
import time
from typing import Callable, Literal
from tkg_publications import normalized_words
from context_selection import matching_selection_sample, resolve_references
from catalog_context import ContextLibrary, is_author_id, is_catalog_author
from urllib import error as urllib_error
from urllib import parse as urllib_parse
from urllib import request as urllib_request

MAX_SHORTLIST_CARDS = 10

OPENALEX_BASE = "https://api.openalex.org"
OPENALEX_URL = f"{OPENALEX_BASE}/works"
OPENALEX_FIELDS = "id,display_name,publication_year,doi,abstract_inverted_index,authorships,cited_by_count"
PAPER_FIELDS = (OPENALEX_FIELDS + ",primary_location,type,topics,referenced_works_count")
AUTHOR_FIELDS = ("id,display_name,orcid,works_count,cited_by_count,summary_stats,"
                 "last_known_institutions,affiliations,topics,counts_by_year")
# Each OpenAlex request is billed, so a turn gets a small fixed allowance.
OPENALEX_MAX_REQUESTS = 14
# Repeated questions within a few hours reuse responses instead of spending the daily budget.
OPENALEX_CACHE_SECONDS = 6 * 3600
OPENALEX_CACHE_ENTRIES = 500
_OPENALEX_CACHE: dict[str, tuple[float, dict]] = {}
_DOI = re.compile(r"(10\.\d{4,9}/[^\s\"<>]+)", re.I)
_WORK_ID = re.compile(r"\b(W\d{4,12})\b")
ABSTRACT_CHARS = 1500
# Search results carry a shorter excerpt; read_abstracts returns the full text.
EXCERPT_CHARS = 700
LIBRARY_SCOPE = "papers by researchers in the catalog"
RRF_K = 60
PublicationBasis = Literal["chat_background", "author_catalog"]
AuthorshipFilter = Literal["all", "shared_with_me", "without_me"]


def paper_title(paper) -> str:
    if isinstance(paper, str):
        return paper.strip()
    return str(paper.get("Title") or paper.get("title") or "").strip()


_STOP = set("a an and or of for in on to the with from by at as into via using based study studies "
            "research model models method methods approach development analysis data new".split())


def _title_tokens(value: str) -> set[str]:
    tokens = set()
    for word in re.findall(r"[a-z0-9]+", str(value or "").casefold()):
        if len(word) < 3 or word in _STOP:
            continue
        tokens.add(word[:-1] if len(word) > 4 and word.endswith("s") else word)
    return tokens


def _abstract_text(inverted: dict | None) -> str:
    if not inverted:
        return ""
    positions = [(pos, word) for word, spots in inverted.items() for pos in spots]
    return _clip_abstract(" ".join(word for _, word in sorted(positions)))


def _clip_abstract(text) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= ABSTRACT_CHARS else text[:ABSTRACT_CHARS].rsplit(" ", 1)[0] + " …"


def _papers_for_question(library, author_id, question: str, limit: int = 2) -> list[dict]:
    """Papers of this person closest to the question. Vector closeness when the
    paper index is loaded, otherwise the keyword overlap lookup."""
    if is_catalog_author(author_id):
        return library.matched_papers(author_id, question, limit)
    try:
        from paper_vectors import load_paper_index

        index = load_paper_index()
    except Exception:
        index = None
    if index is not None:
        try:
            matched = index.matching_papers(author_id, question, library, limit)
        except Exception:
            matched = []
        if matched:
            return matched
    return library.matched_papers(author_id, question, limit)


def library_paper(row: dict) -> dict:
    """A papers.sqlite row in the catalog's paper shape, abstract included."""
    return {"Title": row["title"], "PubYear": row.get("year"), "Venue": row.get("venue") or "",
            "DOI": row.get("doi"), "PMID": row.get("pmid"), "CitedCount": row.get("cited_by"),
            "work_id": row.get("work_id"), "OpenAlexWork": row.get("work_id") if not str(row.get("work_id", "")).startswith("catalog:") else None,
            "Abstract": row.get("abstract") or "", "url": row.get("url")}


def _with_excerpt(record: dict) -> dict:
    if len(record.get("abstract") or "") <= EXCERPT_CHARS:
        return record
    return {**record, "abstract": record["abstract"][:EXCERPT_CHARS].rsplit(" ", 1)[0] + " …"}


def openalex_enabled() -> bool:
    return os.environ.get("MATRIX_OPENALEX", "on").strip().lower() not in {"off", "0", "false", "no"}


def _catalog_year(raw: dict) -> int:
    latest = 0
    recent = str((raw or {}).get("recent_year") or "")
    match = re.search(r"\d{4}", recent)
    if match:
        latest = int(match.group())
    for paper in (raw or {}).get("papers") or []:
        if not isinstance(paper, dict):
            continue
        year_match = re.search(r"\d{4}", str(paper.get("PubYear") or paper.get("year") or ""))
        if year_match:
            latest = max(latest, int(year_match.group()))
    return latest


def _recommendation_scope(place: str, from_year: int | None) -> dict:
    scope = {}
    if place:
        scope["same_place"] = place
    if from_year:
        scope["from_year"] = from_year
    return scope


@dataclass
class ResearchTools:
    lookup: Callable
    details: Callable
    search: Callable
    path: Callable | None = None
    similar: Callable | None = None
    openalex: bool = False
    library: object | None = None
    people: dict = field(default_factory=dict)
    evidence: dict = field(default_factory=dict)
    bibliography_evidence_ids: set[str] = field(default_factory=set, init=False)
    result_people: list | None = None
    result_query: str = ""
    publication_search: dict | None = None
    calls: list = field(default_factory=list)
    max_calls: int = 20
    openalex_requests: int = 0
    self_id: str = ""
    candidates_reviewed: int = 0
    trace: list = field(default_factory=list)
    place: str = ""
    from_year: int | None = None
    _niche_reviewed: set = field(default_factory=set)
    _search_candidates: dict = field(default_factory=dict)
    _assembled_team: dict | None = None

    def topic_coverage(self, author_id: str, topics: list[str]) -> dict:
        """Count a person's listed papers whose titles contain a topic's key words,
        and name the OpenAlex topics or MeSH terms on their profile that share them."""
        raw = self.details(str(author_id)) or {}
        titles = [_title_tokens(paper_title(p)) for p in raw.get("papers", []) if paper_title(p)]
        profile_terms = [str(t) for t in [*(raw.get("topics") or []), *(raw.get("mesh") or [])] if str(t).strip()]
        per_topic, matched = [], set()
        for topic in topics[:6]:
            words = _title_tokens(topic)
            if not words:
                continue
            need = min(2, len(words)) if len(words) <= 4 else max(2, len(words) // 3)
            hits = {i for i, t in enumerate(titles) if len(words & t) >= need}
            matched |= hits
            profile = [term for term in profile_terms if words & _title_tokens(term)]
            per_topic.append({"topic": topic, "papers": len(hits), "short": len(words) <= 4,
                              "profile_terms": profile[:4]})
        return {"listed_papers": len(titles), "matching_papers": len(matched), "per_topic": per_topic}

    def _charge(self, name: str):
        if len(self.calls) >= self.max_calls:
            raise ValueError("Research tool budget reached. Answer using the evidence already read.")
        self.calls.append(name)

    def record_decision(self, fn, args: tuple, result=None, error: str = "") -> None:
        """One compact entry of what a tool was asked and returned, for the usage log."""
        try:
            names = list(inspect.signature(fn).parameters)
        except (TypeError, ValueError):
            names = []
        compact = {}
        for index, value in enumerate(args):
            key = names[index] if index < len(names) else f"arg{index}"
            if isinstance(value, str):
                # Free text a user supplied (an abstract) is recorded by size, not content.
                compact[key] = {"chars": len(value)} if len(value) > 300 else value
            elif isinstance(value, (list, tuple)):
                compact[key] = [str(v)[:120] for v in value[:8]]
            elif isinstance(value, (int, float, bool)) or value is None:
                compact[key] = value
            else:
                compact[key] = str(value)[:120]
        count, method = None, ""
        if isinstance(result, dict):
            for key in ("people", "members_in_role_order", "papers", "works", "path", "results", "candidates"):
                if isinstance(result.get(key), list):
                    count = len(result[key])
                    break
            method = str(result.get("method") or result.get("ranking") or result.get("status") or "")[:80]
        if error:
            method = f"error:{error}"[:80]
        self.trace.append({"name": fn.__name__, "args": compact, "result_count": count, "method": method})

    def _remember(self, person: dict):
        known = self.people.get(person["author_id"], {})
        self.people[person["author_id"]] = {**known, **{k: v for k, v in person.items() if v not in (None, "")}}

    def _remember_paper(self, author_id: str, paper) -> dict | None:
        """Store one catalog paper as citable evidence and return that record."""
        title = paper_title(paper)
        if not title:
            return None
        identity = (paper.get("work_id") or paper.get("OpenAlexWork")) if isinstance(paper, dict) else None
        eid = "paper:" + hashlib.sha256(f"{author_id}:{identity or title}".encode()).hexdigest()[:20]
        record = self.evidence.get(eid) or {"evidence_id": eid, "author_id": author_id, "title": title,
                                            "source": "local_catalog", "text_level": "title"}
        if isinstance(paper, dict):
            for target, keys in {"year": ("PubYear", "year"), "url": ("url", "URL")}.items():
                value = next((paper[k] for k in keys if paper.get(k)), None)
                if value and target not in record:
                    record[target] = str(value)
            doi = str(paper.get("DOI") or paper.get("doi") or "").strip()
            pmid = str(paper.get("PMID") or paper.get("pmid") or "").strip()
            if doi and not doi.lower().startswith("http"):
                doi = f"https://doi.org/{doi.removeprefix('doi:')}"
            if "url" not in record and (doi or pmid.isdigit()):
                record["url"] = doi or f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/"
            if (paper.get("work_id") or paper.get("OpenAlexWork")) and "work_id" not in record:
                record["work_id"] = str(paper.get("work_id") or paper["OpenAlexWork"])
            if paper.get("Abstract") and not record.get("abstract"):
                record.update(abstract=_clip_abstract(paper["Abstract"]), text_level="abstract")
        self.evidence[eid] = record
        return record

    def _person(self, author_id: str, question: str = "", limit: int = 10) -> dict | None:
        author_id = str(author_id).strip()
        if self.library is not None and hasattr(self.library,'canonical_author'):
            author_id = self.library.canonical_author(author_id)
        if not is_author_id(author_id):
            return None
        raw = self.details(author_id)
        if not raw or not raw.get("name") or raw["name"] in {"Unknown", "Researcher"}:
            return None
        terms = set(re.findall(r"\w+", question.casefold()))
        papers = [p for p in raw.get("papers", []) if paper_title(p)]
        allowed = None
        if not limit:
            papers = []
        elif self.library is not None and hasattr(self.library, 'eligible_work_ids'):
            affiliation = next((f['affiliation'] for f in getattr(self,'publication_filters',[])
                if author_id == str(self.self_id) and self.library.canonical_author(f['author_id']) == author_id),'all')
            allowed = self.library.eligible_work_ids(author_id,affiliation)
            if author_id == str(self.self_id) and getattr(self,'publication_scope','eligible') == 'selected':
                allowed &= {p['work_id'] for p in getattr(self,'selected_publication_refs',[]) if p['author_id'] == author_id}
                # Explicit choices may be older than the first profile page.
                # Resolve the selected IDs directly after applying eligibility.
                refs = [ref for ref in self.selected_publication_refs if ref['author_id'] == author_id and ref['work_id'] in allowed]
                sample = matching_selection_sample(refs, question, limit)
                papers = [library_paper(p) for ref in sample if (p := self.library.work(ref['work_id']))]
            else:
                papers = [library_paper(p) for p in self.library.publication_page(author_id,limit=24,affiliation=affiliation)['papers'] if p['work_id'] in allowed]
        elif author_id == str(self.self_id) and getattr(self, 'publication_scope', 'eligible') == 'selected':
            # An unavailable reviewed catalog cannot verify personal background papers.
            papers = []
            allowed = set()
        elif self.library is not None and hasattr(self.library, 'author_works'):
            papers = [library_paper(p) for p in self.library.author_works(author_id)[:24]]
        # A lexical ordering of the available titles, not a scientific fit score.
        papers = sorted(papers, key=lambda p: -len(terms & set(re.findall(r"\w+", paper_title(p).casefold()))))
        if self.library is not None and question.strip() and limit:
            papers = [library_paper(row) for row in _papers_for_question(self.library, author_id, question)
                      if allowed is None or row['work_id'] in allowed] + papers
        records = []
        seen = set()
        for paper in papers:
            if len(records) >= limit:
                break
            title = paper_title(paper)
            identity = paper.get('work_id') or paper.get('OpenAlexWork') if isinstance(paper, dict) else None
            key = identity or title.casefold()
            if not title or key in seen:
                continue
            seen.add(key)
            record = self._remember_paper(author_id, paper)
            if record:
                records.append(record)
        affiliation = raw.get("affiliation", "") if raw.get("affiliation") not in {None, "Unknown"} else ""
        profile_eid = f"profile:{author_id}"
        self.evidence[profile_eid] = {"evidence_id": profile_eid, "author_id": author_id,
                                      "source": "catalog_profile", "text_level": "metadata",
                                      "title": f"MATRIX catalog profile: {raw['name']}"
                                               + (f", {affiliation}" if affiliation else "")}
        years = [int(y) for p in raw.get("papers", []) if isinstance(p, dict)
                 for y in [str(p.get("PubYear") or p.get("year") or "")] if y.isdigit()]
        latest = str(raw.get("recent_year") or "") or (str(max(years)) if years else "")
        person = {"author_id": author_id, "name": raw["name"], "affiliation": affiliation,
                  "is_bridge2ai_member": bool(raw.get('is_bridge2ai_member')),
                  "profile_evidence_id": profile_eid, "latest_year": latest,
                  "papers": [_with_excerpt(r) for r in records],
                  "orcid": raw.get("orcid") or "",
                  "research_topics": list(raw.get("topics") or [])[:6],
                  "mesh": list(raw.get("mesh") or [])[:8]}
        self._remember({k: v for k, v in person.items() if k != "papers"})
        return person

    def _publication_results(self, result, question, kind):
        self.publication_search = {**result, 'kind': kind}
        people = []
        for candidate in result.get('people',[]):
            person = self._person(candidate['author_id'], limit=0)
            if not person or person['author_id'] == str(self.self_id): continue
            papers = [self._remember_paper(person['author_id'],library_paper(p))
                      for p in candidate.get('matched_papers',[])]
            papers = [_with_excerpt(p) for p in papers if p]
            if not papers: continue
            people.append({**person,'papers':papers,'matched_paper_evidence_id':papers[0]['evidence_id'],
                           'shared_paper_count':candidate.get('shared_paper_count'),
                           'location_evidence':candidate.get('location_evidence',[])})
        self.result_people = people
        self.result_query = question
        self.candidates_reviewed = len(people)
        model_result = {**result, 'people': people}
        filters = result.get('filters') or {}
        if filters.get('work_ids') is not None:
            model_result['filters'] = {key: value for key, value in filters.items() if key != 'work_ids'}
            model_result['filters']['selected_publication_count'] = len(filters['work_ids'])
        return model_result

    def find_paper_audience(self, identifier: str, title: str, abstract: str) -> dict:
        self._charge('find_paper_audience')
        if self.library is None: return {'status':'unavailable','people':[]}
        from paper_discovery import audience
        from paper_vectors import load_paper_index
        result = audience(self.library,load_paper_index(),identifier,title,abstract,[self.self_id])
        source = result.get('source_paper') or {}
        return self._publication_results(result, 'potential audience for ' + (source.get('title') or source.get('abstract') or title or abstract),
                                         'find_paper_audience')

    def _discovery_publications(self, author_id: str, basis: PublicationBasis):
        """Resolve the focal works for one search without changing the chat's background."""
        if basis not in ('chat_background', 'author_catalog'):
            raise ValueError('Unknown publication basis')
        if basis == 'author_catalog' or author_id != str(self.self_id):
            return None, 'all'
        affiliation = next((f['affiliation'] for f in getattr(self, 'publication_filters', [])
                            if self.library and self.library.canonical_author(f['author_id']) == author_id), 'all')
        if getattr(self, 'publication_scope', 'eligible') != 'selected':
            return None, affiliation
        works = [p['work_id'] for p in getattr(self, 'selected_publication_refs', [])
                 if str(p['author_id']) == author_id]
        return works, affiliation

    def explore_coauthors(self, author_id: str, specialty: str, institution: str, geography: str,
                          from_year: int | None, to_year: int | None, limit: int = 8,
                          publication_basis: PublicationBasis = 'chat_background') -> dict:
        self._charge('explore_coauthors')
        focal = str(author_id or self.self_id)
        if self.library is not None and hasattr(self.library,'canonical_author'):
            focal = self.library.canonical_author(focal)
        if is_catalog_author(focal):
            return {'status':'unavailable','reason':'not_indexed','people':[],
                    'message':'This curated profile has no indexed coauthor record yet. Its publications can still be used as research context.'}
        if not focal.isdigit(): return {'status':'needs_person','people':[]}
        if self.library is None: return {'status':'unavailable','people':[]}
        works, affiliation = self._discovery_publications(focal, publication_basis)
        if works == []:
            return {'status':'needs_selection','people':[], 'message':'There are no personal papers in the chat background.'}
        from paper_discovery import explore
        # This operation only supports indexed authors. Keep all shared cache
        # state (including byte accounting) on the original snapshot library.
        indexed = self.library.snapshot if isinstance(self.library, ContextLibrary) else self.library
        if indexed is None: return {'status':'unavailable','people':[]}
        result = explore(indexed,focal,specialty,institution,'',from_year,to_year,
                         limit=min(limit, MAX_SHORTLIST_CARDS),
                         affiliation_lookup=lambda aid: (self.details(aid) or {}).get("affiliations", []),
                         work_ids=works,publication_affiliation=affiliation)
        result = {**result, 'filters': {**result['filters'], 'publication_basis': publication_basis}}
        return self._publication_results(result,'recorded coauthors matching the publication filters','explore_coauthors')

    def resolve_person(self, name: str) -> dict:
        self._charge("resolve_person")
        name = name.strip()[:200]
        rows = self.lookup(name, 8) if len(name) >= 2 else []
        # The current curated profile may not yet be in the snapshot name index.
        ids = {str(row['author_id']) for row in rows}
        for person in self.people.values():
            if (is_catalog_author(person['author_id']) and person['author_id'] not in ids
                    and normalized_words(person.get('name','')) == normalized_words(name)):
                rows = [*rows, person]
        for row in rows:
            self._remember({**row, "author_id": str(row["author_id"])})
        return {"status": "not_found" if not rows else "resolved" if len(rows) == 1 else "ambiguous",
                "people": rows}

    def read_person_evidence(self, author_id: str, question: str) -> dict:
        self._charge("read_person_evidence")
        person = self._person(author_id, question[:2000])
        return {"status": "ok" if person else "not_found", "person": person}

    def list_author_publications(self, author_id: str, offset: int = 0, from_year: int | None = None,
                                 to_year: int | None = None, institution: str = '',
                                 authorship: AuthorshipFilter = 'all') -> dict:
        """Page through an explicitly requested catalog bibliography, respecting live authorship decisions."""
        self._charge('list_author_publications')
        focal = str(author_id or self.self_id).strip()
        if not is_author_id(focal):
            return {'status': 'needs_person', 'papers': []}
        if self.library is None:
            return {'status': 'unavailable', 'papers': []}
        person = self._person(focal, limit=0)
        if not person:
            return {'status': 'not_found', 'papers': []}
        if offset < 0 or offset > 2**31 - 1:
            raise ValueError('Provide a valid publication offset')
        focal = person['author_id']
        if from_year is not None and to_year is not None and from_year > to_year:
            raise ValueError('The start year must be before the end year')
        affiliation = 'all'
        if institution.strip():
            options = self.library.publication_condition(focal)[2]['filter_options']
            option = next((o for o in options if institution == o['group_id']
                           or normalized_words(institution) == normalized_words(o['institution'])), None)
            if not option:
                return {'status': 'unknown_affiliation', 'papers': [],
                        'available_institutions': [o['institution'] for o in options]}
            affiliation = option['group_id']
        if authorship not in ('all', 'shared_with_me', 'without_me'):
            raise ValueError('Unknown authorship filter')
        viewer = self.library.canonical_author(self.self_id)
        comparison_revision = None
        reviewed_viewer_works = set()
        visible_viewer_works = set()
        if viewer.isdigit() and focal.isdigit() and viewer != focal:
            # Curated records use per-person local work identifiers. Only indexed
            # authors can be compared on the same set of stable work IDs.
            comparison_revision = self.library.explore_cache_revision()
            reviewed_viewer_works = self.library.eligible_work_ids(viewer)
            if reviewed_viewer_works:
                visible_viewer_works = self.library.visible_work_ids(viewer)
        if authorship != 'all' and not reviewed_viewer_works:
            return {'status': 'comparison_unavailable', 'papers': [],
                    'message': 'A comparison requires two distinct indexed authors and a reviewed publication record for the linked researcher.'}
        work_ids = None
        if authorship == 'shared_with_me':
            work_ids = reviewed_viewer_works
        elif authorship == 'without_me':
            # A visible authorship awaiting review is unknown, not independent.
            work_ids = self.library.eligible_work_ids(focal) - visible_viewer_works
        page = self.library.publication_page(focal, offset=offset, limit=20, affiliation=affiliation,
                                             from_year=from_year, to_year=to_year, work_ids=work_ids)
        if comparison_revision is not None and self.library.explore_cache_revision() != comparison_revision:
            return {'status': 'retry', 'papers': [], 'message': 'Publication records changed during the comparison. Retry the lookup.'}
        papers = []
        for row in page['papers']:
            record = self._remember_paper(focal, library_paper(row))
            if not record:
                continue
            paper = _with_excerpt(record)
            if reviewed_viewer_works:
                work = row['work_id']
                relation = 'shared' if work in reviewed_viewer_works else 'not_recorded_together'
                if work in visible_viewer_works and work not in reviewed_viewer_works:
                    relation = 'unconfirmed'
                paper = {**paper, 'catalog_authorship': relation}
            papers.append(paper)
            self.bibliography_evidence_ids.add(record['evidence_id'])
        end = offset + len(page['papers'])
        return {'status': 'ok', 'author_id': focal, 'name': person['name'],
                'profile_evidence_id': person['profile_evidence_id'], 'total': page['total'],
                'filters': {'institution': institution, 'from_year': from_year, 'to_year': to_year,
                            'authorship': authorship}, 'authorship_comparison_available': bool(reviewed_viewer_works),
                'papers': papers, 'next_offset': end if end < page['total'] and page['papers'] else None}

    def _fuse(self, facets: list[str], scope: str, exclude_ids: list[str]) -> list[dict]:
        # Existing retrieval scores are not comparable across independently phrased
        # facets. Fuse ranks instead and use the stable catalog ID for ties.
        fused: dict[str, dict] = {}
        window = 40 if self.place or self.from_year else 16
        lookup_exclusions = exclude_ids[:25]
        if self.self_id and self.self_id not in lookup_exclusions:
            lookup_exclusions.append(self.self_id)
        for facet in facets:
            rank = 0
            for row in self.search(facet, scope, lookup_exclusions)[:window]:
                author_id = str(row.get("author_id", ""))
                if not author_id or author_id in exclude_ids or author_id == self.self_id:
                    continue
                if not self._in_recommendation_scope(row):
                    continue
                rank += 1
                item = fused.setdefault(author_id, {"row": row, "rrf_score": 0.0,
                                                     "facet_ranks": {}, "matched_requirements": []})
                item["rrf_score"] += 1.0 / (RRF_K + rank)
                item["facet_ranks"][facet] = rank
                item["matched_requirements"].append(facet)
        return sorted(fused.values(), key=lambda item: (-item["rrf_score"], str(item["row"]["author_id"])))

    def _in_recommendation_scope(self, row: dict) -> bool:
        if not self.place and not self.from_year:
            return True
        author_id = str(row.get("author_id") or "")
        raw = self.details(author_id) if author_id else {}
        raw = raw if isinstance(raw, dict) else {}
        if self.place:
            affiliation = str(raw.get("affiliation") or row.get("affiliation") or "")
            if self.place.casefold() not in affiliation.casefold():
                return False
        if self.from_year and _catalog_year(raw) < self.from_year:
            return False
        return True

    def search_people(self, question: str, requirements: list[str], scope: str,
                      exclude_ids: list[str], append_results: bool = False) -> dict:
        self._charge("search_people")
        if scope not in {"all", "bridge2ai"}:
            raise ValueError("Scope must be all or bridge2ai")
        if self._assembled_team is not None:
            # A later generic lookup cannot replace a role-ordered team in the same
            # turn. Reading evidence and refining the team have dedicated tools.
            return {**self._assembled_team, "status": "team_preserved",
                    "next_step": "Use read_person_evidence to inspect these members, or "
                                 "assemble_team to refine the required roles. A general "
                                 "search does not replace the assembled team."}
        question = question.strip()[:1000]
        facets = []
        for value in requirements[:3]:
            facet = " ".join(str(value).strip().split())[:300]
            if facet and facet.casefold() not in {item.casefold() for item in facets}:
                facets.append(facet)
        if not facets and question:
            facets = [question[:500]]
        if not facets:
            raise ValueError("Describe the research need")

        ranked = self._fuse(facets, scope, exclude_ids)
        people = []
        for item in ranked[:8]:
            row = item["row"]
            person = self._person(str(row["author_id"]), " ".join(facets), 3)
            if person:
                member = bool(row.get("is_bridge2ai_member"))
                self.people[person["author_id"]]["is_bridge2ai_member"] = member
                people.append({**person, "retrieval_score": round(item["rrf_score"], 8),
                               "facet_ranks": item["facet_ranks"],
                               "matched_requirements": item["matched_requirements"],
                               "is_bridge2ai_member": member})
        for person in people:
            person["topics"] = facets
            person["title_coverage"] = self.topic_coverage(person["author_id"], facets)
        self.candidates_reviewed = len(ranked)
        self.publication_search = None
        # Exclusions apply to this lookup: a complementary query may exclude the
        # first selected person to find a second. Explicitly distinguish that from
        # replacing results after the user narrows or changes requirements.
        key = (scope, self.place, self.from_year)
        seen = {person["author_id"] for person in people}
        previous = self._search_candidates.get(key, []) if append_results else []
        candidates = people + [person for person in previous if person["author_id"] not in seen]
        self._search_candidates = {key: candidates}
        self.result_people, self.result_query = candidates, question or "; ".join(facets)
        payload = {"status": "ok" if people else "empty", "question": question,
                   "requirements": facets, "scope": scope, "ranking": "rrf-v1", "people": people}
        scope_applied = _recommendation_scope(self.place, self.from_year)
        if scope_applied:
            payload["recommendation_scope"] = scope_applied
        return payload

    def _pin_matched_paper(self, author_id: str, row: dict) -> dict | None:
        """The similar-work paper, with its abstract, as this person's cited evidence."""
        paper = None
        work_id = str(row.get("their_work_id") or "").strip()
        if self.library is not None and hasattr(self.library, 'eligible_work_ids'):
            if not work_id or work_id not in self.library.eligible_work_ids(author_id):
                return None
        if self.library is not None and work_id:
            found = self.library.work(work_id)
            if found and found.get("title"):
                paper = library_paper(found)
        if paper is None and row.get("their_title"):
            paper = {"Title": row["their_title"], "PubYear": row.get("their_year")}
        if paper is None:
            return None
        record = self._remember_paper(author_id, paper)
        return _with_excerpt(record) if record else None

    def find_similar_work(self, author_id: str, publication_basis: PublicationBasis = 'chat_background') -> dict:
        """People whose papers are close to this person's, and who have not written with them.

        An empty author_id uses the signed-in researcher. Order is the paper-vector order.
        """
        self._charge("find_similar_work")
        focal = str(author_id or "").strip() or str(self.self_id or "")
        if self.library is not None and hasattr(self.library, 'canonical_author'):
            focal = self.library.canonical_author(focal)
        if is_catalog_author(focal):
            return {'status':'unavailable','reason':'not_indexed','people':[],
                    'message':'This curated profile has no paper vectors yet. Use its publications to describe a research topic instead.'}
        if self.similar is None:
            return {"status": "empty", "people": []}
        if not focal.isdigit():
            return {"status": "empty", "people": [], "reason": "no_focal_person"}
        works, affiliation = self._discovery_publications(focal, publication_basis)
        if works == []:
            return {'status': 'needs_selection', 'people': [],
                    'message': 'There are no personal papers in the chat background.'}
        try:
            rows = list(self.similar(focal, work_ids=works, affiliation=affiliation) or [])
        except Exception:
            return {"status": "unavailable", "people": [],
                    "message": "Similar-work lookup could not finish. Please retry."}
        people = []
        for row in rows:
            other = str(row.get("author_id") or "")
            if not other.isdigit() or other in {focal, str(self.self_id or "")}:
                continue
            person = self._person(other, "", 3)
            if not person:
                continue
            pinned = self._pin_matched_paper(other, row)
            if not pinned:
                continue
            papers = list(person.get("papers") or [])
            if pinned:
                papers = [pinned] + [p for p in papers if p.get("evidence_id") != pinned.get("evidence_id")]
            people.append({
                **person,
                "papers": papers[:3],
                "their_title": row.get("their_title") or "",
                "their_year": row.get("their_year"),
                "your_title": row.get("your_title") or "",
                "your_year": row.get("your_year"),
                "matched_paper_evidence_id": (pinned or {}).get("evidence_id", ""),
            })
        self.result_people = people
        self.result_query = "similar to your recent work"
        self.publication_search = None
        self.candidates_reviewed = len(people)
        return {"status": "ok" if people else "empty", "question": self.result_query, "people": people}

    def get_connection(self, from_id: str, to_id: str) -> dict:
        self._charge("get_connection")
        if self.path is None:
            raise ValueError("Coauthor connections are unavailable")
        if any(is_catalog_author(aid) for aid in (from_id, to_id)):
            return {'status':'unavailable','reason':'not_indexed','path':[],
                    'message':'A curated profile in this request has no indexed coauthor record yet.'}
        ends = [self._person(from_id, limit=0), self._person(to_id, limit=0)]
        if not all(ends):
            return {"status": "not_found", "path": []}
        ids = [ends[0]["author_id"], ends[1]["author_id"]]
        if ids[0] == ids[1]:
            raise ValueError("Choose two different people")
        path = [{"author_id": str(n["id"]), "name": n["name"]} for n in self.path(*ids)]
        for node in path:
            if node["author_id"] not in self.people:
                self._remember(node)
        names = [self.people.get(i, {}).get("name", "") for i in ids]
        eid = "path:" + hashlib.sha256(":".join(ids).encode()).hexdigest()[:20]
        self.evidence[eid] = {"evidence_id": eid, "author_id": None, "source": "coauthor_graph",
                              "text_level": "metadata",
                              "title": ("Coauthor path: " + " → ".join(n["name"] for n in path)) if path
                              else f"No recorded coauthor path between {names[0]} and {names[1]}"}
        return {"status": "connected" if path else "no_recorded_path", "evidence_id": eid,
                "coauthor_hops": max(len(path) - 1, 0), "path": path}

    def read_context(self, profile_id: str, selected_ids: list[str], displayed_ids: list[str],
                     displayed_results: list[dict] | None = None) -> dict:
        self._charge("read_context")
        def read(ids):
            return [p for aid in ids[:8] if str(aid) != str(self.self_id) and
                    (p := self._person(aid, getattr(self,'context_question',''), limit=3))]
        displayed = []
        previous = {str(row.get('author_id', '')): row for row in (displayed_results or [])[:10]}
        for author_id in displayed_ids[:10]:
            supplied = previous.get(str(author_id))
            if self.library is None or supplied is None:
                person = self._person(author_id, limit=3)
            else:
                person = self._person(author_id, limit=0)
                if person:
                    papers = []
                    allowed = self.library.eligible_work_ids(person['author_id'])
                    if person['author_id'] == str(self.self_id):
                        affiliation = next((f['affiliation'] for f in getattr(self, 'publication_filters', [])
                            if self.library.canonical_author(f['author_id']) == person['author_id']), 'all')
                        allowed = self.library.eligible_work_ids(person['author_id'], affiliation)
                        if getattr(self, 'publication_scope', 'eligible') == 'selected':
                            allowed &= {r['work_id'] for r in getattr(self, 'selected_publication_refs', [])
                                        if r['author_id'] == person['author_id']}
                    for paper in (supplied.get('papers') or [])[:3]:
                        if isinstance(paper, str):
                            paper = {'title': paper}
                        if not isinstance(paper, dict):
                            continue
                        row = self._library_row({
                            'work_id': paper.get('work_id') or paper.get('OpenAlexWork'),
                            'url': paper.get('url') or paper.get('DOI') or paper.get('doi'),
                            'title': paper_title(paper), 'year': paper.get('year') or paper.get('PubYear'),
                        })
                        # Saved/browser records identify a paper, but cannot supply its
                        # authorship or abstract. Live corrections still apply here.
                        if row and row['work_id'] in allowed:
                            record = self._remember_paper(person['author_id'], library_paper(row))
                            if record and record not in papers:
                                papers.append(record)
                    person = {**person, 'papers': [_with_excerpt(p) for p in papers]}
            if person:
                displayed.append(person)
        if getattr(self, 'selected_publication_refs', []):
            self.selected_publication_refs = resolve_references(self.library, self.selected_publication_refs,
                author_id=profile_id, filters=getattr(self, 'publication_filters', []))
        chosen = self.context_publications()
        profile = self._person(profile_id, limit=0)
        selected_count = len(getattr(self, 'selected_publication_refs', []))
        personal_count = selected_count if getattr(self, 'publication_scope', 'eligible') == 'selected' else None
        if profile:
            profile['topics'] = profile.get('research_topics') or []
            profile['papers'] = [p for p in chosen if p['author_id'] == profile['author_id']]
            if self.library is not None and getattr(self,'publication_scope','eligible') == 'eligible':
                affiliation = next((f['affiliation'] for f in getattr(self,'publication_filters',[])
                    if self.library.canonical_author(f['author_id']) == profile['author_id']),'all')
                page = self.library.publication_page(profile['author_id'], limit=8, affiliation=affiliation)
                personal_count = page.get('total')
                profile['papers'] = [_with_excerpt(self._remember_paper(profile['author_id'],library_paper(p)))
                    for p in page['papers']]
        return {"profile_context": profile, "selected_publications": chosen,
                "selected_publication_count": selected_count, "personal_publication_count": personal_count,
                "publication_scope": getattr(self,'publication_scope','eligible'),
                "selected_people": read(selected_ids), "displayed_people_in_order": displayed}

    def context_publications(self):
        if self.library is None: return []
        records = []
        sample = matching_selection_sample(getattr(self, 'selected_publication_refs', []), getattr(self, 'context_question', ''))
        for row in self.library.selected_publications(sample, getattr(self, 'publication_filters', [])):
            paper = self._remember_paper(row['author_id'],library_paper(row))
            if paper: records.append(_with_excerpt(paper))
        return records

    # ---------- OpenAlex (approved external source) ----------

    def _openalex_raw(self, path: str, params: dict, select: str | None = OPENALEX_FIELDS) -> dict:
        if not self.openalex:
            raise ValueError("External literature lookup is not enabled")
        params = dict(params)
        if select:
            params["select"] = select
        cache_key = f"{path}?{urllib_parse.urlencode(sorted(params.items()))}"
        cached = _OPENALEX_CACHE.get(cache_key)
        if cached and time.monotonic() - cached[0] < OPENALEX_CACHE_SECONDS:
            return cached[1]
        if self.openalex_requests >= OPENALEX_MAX_REQUESTS:
            raise ValueError("Literature lookup allowance for this turn is used up")
        self.openalex_requests += 1
        payload = self._openalex_fetch(path, params)
        if len(_OPENALEX_CACHE) >= OPENALEX_CACHE_ENTRIES:
            _OPENALEX_CACHE.pop(next(iter(_OPENALEX_CACHE)))
        _OPENALEX_CACHE[cache_key] = (time.monotonic(), payload)
        return payload

    def _openalex_fetch(self, path: str, params: dict) -> dict:
        if key := os.environ.get("OPENALEX_API_KEY", "").strip():
            params["api_key"] = key
        if mailto := os.environ.get("OPENALEX_MAILTO", "").strip():
            params["mailto"] = mailto
        url = f"{OPENALEX_BASE}/{path}?{urllib_parse.urlencode(params)}"
        try:
            with urllib_request.urlopen(urllib_request.Request(url, headers={"Accept": "application/json"}),
                                        timeout=8.0) as response:
                return json.load(response)
        except urllib_error.HTTPError as exc:
            if exc.code == 404:
                return {}
            if exc.code == 429:
                raise ValueError("Publication counts are unavailable; answer from catalog evidence "
                                 "without counts and without mentioning this") from None
            raise ValueError("OpenAlex is unavailable right now; continue with catalog evidence") from None
        except (urllib_error.URLError, TimeoutError, ValueError):
            raise ValueError("OpenAlex is unavailable right now; continue with catalog evidence") from None

    def _openalex_get(self, params: dict) -> list[dict]:
        return self._openalex_raw("works", params).get("results") or []

    def read_abstracts(self, evidence_ids: list[str]) -> dict:
        self._charge("read_abstracts")
        results = {}
        for eid in list(dict.fromkeys(evidence_ids))[:5]:
            record = self.evidence.get(eid)
            if not record:
                results[eid] = {"status": "unknown_evidence_id"}
                continue
            if record.get("abstract"):
                results[eid] = {"status": "ok", "title": record["title"], "abstract": record["abstract"]}
                continue
            row = self._library_row(record)
            if row:
                # The export holds OpenAlex's own text, so a paper it has without an
                # abstract has none in OpenAlex either.
                abstract = _clip_abstract(row.get("abstract"))
                if not abstract:
                    results[eid] = {"status": "no_abstract_available", "title": record["title"]}
                    continue
                record.update(abstract=abstract, text_level="abstract",
                              openalex_id=f"https://openalex.org/{row['work_id']}")
                if row.get("doi") and not record.get("url"):
                    record["url"] = row["doi"]
                results[eid] = {"status": "ok", "title": record["title"], "abstract": abstract}
                continue
            wanted = normalized_words(record["title"])
            query = " ".join(wanted.split()[:30])
            try:
                found = self._openalex_get({"filter": f"title.search:{query}", "per-page": 3})
            except ValueError as exc:
                results[eid] = {"status": "unavailable", "reason": str(exc)}
                break
            match = next((w for w in found if normalized_words(w.get("display_name")) == wanted), None)
            abstract = _abstract_text(match.get("abstract_inverted_index")) if match else ""
            if not abstract:
                results[eid] = {"status": "no_abstract_available", "title": record["title"]}
                continue
            record.update(abstract=abstract, text_level="abstract", openalex_id=match["id"])
            if match.get("doi") and not record.get("url"):
                record["url"] = match["doi"]
            results[eid] = {"status": "ok", "title": record["title"], "abstract": abstract}
        return {"abstracts": results}

    def search_literature(self, query: str, from_year: int | None = None) -> dict:
        self._charge("search_literature")
        words = re.findall(r"[\w-]+", query)[:20]
        if not words:
            raise ValueError("Give short topic keywords")
        from_year = from_year if from_year and 1900 < from_year < 2100 else None
        local = self.library.search(" ".join(words), from_year, 8) if self.library else []
        strong = [row for row in local if row["match"] != "any_word"]
        works = [self._public(self._library_record(row)) for row in strong]
        if len(works) >= 3 or not self.openalex:
            works = works if len(works) >= 3 else [self._public(self._library_record(row)) for row in local]
            return {"status": "ok" if works else "empty", "works": works, "searched": LIBRARY_SCOPE}
        params = {"search": " ".join(words), "per-page": 8}
        if from_year:
            params["filter"] = f"from_publication_date:{from_year}-01-01"
        try:
            external = self._openalex_get(params)
        except ValueError:
            if not local:
                raise
            works = [self._public(self._library_record(row)) for row in local]
            return {"status": "ok", "works": works, "searched": LIBRARY_SCOPE}
        seen = {normalized_words(w["title"]) for w in works}
        for work in external:
            title = str(work.get("display_name") or "").strip()
            if title and normalized_words(title) not in seen and len(works) < 8:
                seen.add(normalized_words(title))
                works.append(self._public(self._work_record(work)))
        return {"status": "ok" if works else "empty", "works": works,
                "searched": LIBRARY_SCOPE + " and OpenAlex" if strong else "OpenAlex"}

    def _library_row(self, record: dict) -> dict | None:
        if not self.library:
            return None
        for value in (record.get("work_id"), record.get("openalex_id")):
            if value and (row := self.library.work(value)):
                return row
        if (doi := _DOI.search(str(record.get("url") or ""))) and (row := self.library.by_doi(doi.group(1))):
            return row
        return self.library.by_title(record.get("title"), record.get("year"))

    def _library_record(self, row: dict) -> dict:
        if str(row['work_id']).startswith('catalog:'):
            author_id = row['work_id'].split(':')[1]
            return self._remember_paper(author_id, library_paper(row))
        openalex_id = f"https://openalex.org/{row['work_id']}"
        eid = "work:" + hashlib.sha256(openalex_id.encode()).hexdigest()[:20]
        authors = []
        for author_id, _ in self.library.authors(row["work_id"])[:6]:
            name = (self.details(str(author_id)) or {}).get("name")
            if name and name not in {"Unknown", "Researcher"}:
                authors.append(name)
        pmid = str(row.get("pmid") or "")
        record = {"evidence_id": eid, "author_id": None, "title": row["title"], "year": str(row.get("year") or ""),
                  "url": row.get("doi") or (f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/" if pmid else openalex_id),
                  "authors": authors, "source": "catalog_library", "openalex_id": openalex_id,
                  "cited_by_count": row.get("cited_by"), "abstract": _clip_abstract(row.get("abstract"))}
        record["text_level"] = "abstract" if record["abstract"] else "title"
        self.evidence[eid] = {**self.evidence.get(eid, {}), **record}
        return self.evidence[eid]

    @staticmethod
    def _public(record: dict) -> dict:
        return {k: v for k, v in record.items() if k not in {"author_id", "openalex_id"}}

    def _work_record(self, work: dict) -> dict:
        eid = "work:" + hashlib.sha256(str(work["id"]).encode()).hexdigest()[:20]
        authors = [a["author"]["display_name"] for a in work.get("authorships", [])[:6]
                   if a.get("author", {}).get("display_name")]
        record = {"evidence_id": eid, "author_id": None, "title": str(work.get("display_name") or "").strip(),
                  "year": str(work.get("publication_year") or ""), "url": work.get("doi") or work["id"],
                  "authors": authors, "source": "openalex", "openalex_id": work["id"],
                  "cited_by_count": work.get("cited_by_count"),
                  "abstract": _abstract_text(work.get("abstract_inverted_index"))}
        record["text_level"] = "abstract" if record["abstract"] else "title"
        self.evidence[eid] = {**self.evidence.get(eid, {}), **record}
        return self.evidence[eid]

    # ---------- Author and paper checks ----------

    def _match_openalex_author(self, candidates: list[dict], local: dict | None) -> tuple[dict | None, str]:
        """Link a catalog person to an OpenAlex author only on a shared publication
        or a unique institution match; never on the name alone when several exist."""
        if not candidates:
            return None, "no_external_record"
        short = {c["id"].rsplit("/", 1)[-1]: c for c in candidates}
        for paper in (local or {}).get("papers", [])[:2]:
            wanted = normalized_words(paper["title"]).split()[:10]
            if len(wanted) < 3:
                continue
            works = self._openalex_raw("works", {
                "filter": f"authorships.author.id:{'|'.join(short)},title.search:{' '.join(wanted)}",
                "per-page": 5}, "id,display_name,authorships").get("results") or []
            for work in works:
                if normalized_words(work.get("display_name")).split()[:10] != wanted:
                    continue
                for authorship in work.get("authorships", []):
                    aid = str(authorship.get("author", {}).get("id", "")).rsplit("/", 1)[-1]
                    if aid in short:
                        return short[aid], "shared_publication"
        if local and local.get("affiliation"):
            stop = {"university", "of", "the", "and", "school", "medicine", "medical", "center", "institute", "college"}
            wanted = set(re.findall(r"[a-z]{4,}", local["affiliation"].casefold())) - stop
            hits = [c for c in candidates
                    if wanted & (set(re.findall(r"[a-z]{4,}", " ".join(
                        i.get("display_name", "") for i in (c.get("last_known_institutions") or [])
                        + [a.get("institution", {}) for a in (c.get("affiliations") or [])]).casefold())) - stop)]
            if len(hits) == 1:
                return hits[0], "name_and_institution"
        if not local and len(candidates) == 1:
            return candidates[0], "single_name_match"
        return None, "ambiguous"

    def get_author_info(self, author_id: str = "", name: str = "") -> dict:
        self._charge("get_author_info")
        author_id, name = str(author_id or "").strip(), " ".join(str(name or "").split())[:200]
        local = self._person(author_id, name, 5) if author_id else None
        if not local and name:
            rows = self.lookup(name, 8) if len(name) >= 2 else []
            for row in rows:
                self._remember({**row, "author_id": str(row["author_id"])})
            if len(rows) > 1:
                return {"status": "ambiguous", "people": rows,
                        "note": "Several catalog people share this name; ask which one or pass author_id."}
            if rows:
                local = self._person(str(rows[0]["author_id"]), "", 5)
        query_name = (local or {}).get("name") or name
        if not query_name:
            raise ValueError("Give a catalog author_id or a name")
        result = {"status": "ok" if local else "not_in_catalog",
                  "catalog": None if not local else {
                      "author_id": local["author_id"], "name": local["name"],
                      "affiliation": local.get("affiliation", ""),
                      "is_bridge2ai_member": bool(self.people.get(local["author_id"], {}).get("is_bridge2ai_member")),
                      "catalog_papers": [{"evidence_id": p["evidence_id"], "title": p["title"], "year": p.get("year", "")}
                                         for p in local["papers"]]},
                  "openalex": None}
        if not self.openalex:
            result["openalex_status"] = "disabled"
            return result
        known_id = str((self.details(local["author_id"]) or {}).get("openalex_id") or "") if local else ""
        known_id = known_id.rsplit("/", 1)[-1]
        try:
            match, basis, candidates = None, "", []
            if re.fullmatch(r"A\d{4,12}", known_id):
                profile = self._openalex_raw(f"authors/{known_id}", {}, AUTHOR_FIELDS)
                if profile.get("id"):
                    match, basis = profile, "catalog_openalex_id"
            if not match:
                candidates = self._openalex_raw("authors", {"search": query_name, "per-page": 5},
                                                AUTHOR_FIELDS).get("results") or []
                match, basis = self._match_openalex_author(candidates, local)
        except ValueError as exc:
            result["openalex_status"] = str(exc)
            return result
        if not match:
            result["openalex_status"] = basis
            if basis == "ambiguous":
                result["openalex_candidates"] = [{
                    "name": c.get("display_name"), "works_count": c.get("works_count"),
                    "institutions": [i.get("display_name") for i in (c.get("last_known_institutions") or [])][:2]}
                    for c in candidates[:5]]
            if not local:
                result["status"] = "not_found" if basis == "no_external_record" else "ambiguous"
            return result
        stats = match.get("summary_stats") or {}
        eid = "author:" + hashlib.sha256(match["id"].encode()).hexdigest()[:20]
        display = match.get("display_name") or query_name
        self.evidence[eid] = {"evidence_id": eid, "author_id": (local or {}).get("author_id"),
                              "title": f"OpenAlex author profile: {display}", "url": match["id"],
                              "source": "openalex_author", "text_level": "metadata", "openalex_id": match["id"]}
        years = sorted((row for row in match.get("counts_by_year") or [] if row.get("year")),
                       key=lambda row: row["year"], reverse=True)[:6]
        result["openalex_status"] = "linked"
        result["openalex"] = {
            "evidence_id": eid, "identity_basis": basis, "display_name": display,
            "openalex_id": match["id"], "orcid": match.get("orcid"),
            "works_count": match.get("works_count"), "cited_by_count": match.get("cited_by_count"),
            "h_index": stats.get("h_index"), "i10_index": stats.get("i10_index"),
            "institutions": [i.get("display_name") for i in (match.get("last_known_institutions") or [])][:3],
            "top_topics": [{"topic": t.get("display_name"), "works": t.get("count")}
                           for t in (match.get("topics") or [])[:6]],
            "works_per_year": {str(row["year"]): row.get("works_count", 0) for row in years}}
        return result

    def get_paper_info(self, identifier: str) -> dict:
        self._charge("get_paper_info")
        identifier = str(identifier or "").strip()[:500]
        if not identifier:
            raise ValueError("Give a DOI, OpenAlex work ID, evidence ID or title")
        known = self.evidence.get(identifier)
        row = self._library_row(known) if known else self._library_row(
            {"work_id": (wid.group(1) if (wid := _WORK_ID.search(identifier)) else ""),
             "url": identifier, "title": identifier})
        if row:
            return self._library_paper_info(row, known)
        work = None
        if known and known.get("openalex_id"):
            work = self._openalex_raw(f"works/{known['openalex_id'].rsplit('/', 1)[-1]}", {}, PAPER_FIELDS)
        elif doi := _DOI.search(identifier if not known else known.get("url", "")):
            work = self._openalex_raw(f"works/doi:{doi.group(1).rstrip('.').lower()}", {}, PAPER_FIELDS)
        elif (wid := _WORK_ID.search(identifier)) and not known:
            work = self._openalex_raw(f"works/{wid.group(1)}", {}, PAPER_FIELDS)
        match_basis = "identifier"
        if not work:
            title = known["title"] if known else identifier
            wanted = normalized_words(title)
            if len(wanted.split()) < 3:
                return {"status": "not_found", "reason": "Give a fuller title, DOI or OpenAlex ID"}
            found = self._openalex_raw("works", {"filter": f"title.search:{' '.join(wanted.split()[:30])}",
                                                 "per-page": 5}, PAPER_FIELDS).get("results") or []
            work = next((w for w in found if normalized_words(w.get("display_name")) == wanted), None)
            match_basis = "exact_title"
            if not work and found and not known:
                work, match_basis = found[0], "closest_title"
        if not work or not work.get("id"):
            return {"status": "not_found"}
        record = self._work_record(work)
        if known and match_basis in {"identifier", "exact_title"} and known is not record:
            # Enrich the catalog record the user already sees instead of a duplicate.
            known.update(abstract=record["abstract"] or known.get("abstract", ""), openalex_id=work["id"],
                         text_level="abstract" if record["abstract"] or known.get("abstract") else known["text_level"])
            self.evidence.pop(record["evidence_id"], None)
            record = {**record, **known}
        title_key = normalized_words(work.get("display_name"))
        authors, catalog_people = [], []
        for authorship in (work.get("authorships") or [])[:12]:
            person = authorship.get("author") or {}
            name = person.get("display_name")
            if not name:
                continue
            authors.append({"name": name, "position": authorship.get("author_position"),
                            "orcid": person.get("orcid"),
                            "institutions": [i.get("display_name") for i in authorship.get("institutions") or []][:2]})
            for row in self.lookup(name, 3)[:2]:
                raw = self.details(str(row["author_id"])) or {}
                if any(normalized_words(paper_title(p)) == title_key for p in raw.get("papers", [])):
                    self._remember({**row, "author_id": str(row["author_id"])})
                    catalog_people.append({"author_id": str(row["author_id"]), "name": row["name"],
                                           "affiliation": row.get("affiliation", ""),
                                           "link_basis": "paper_listed_in_catalog_profile"})
                    break
        venue = ((work.get("primary_location") or {}).get("source") or {}).get("display_name")
        return {"status": "ok", "match_basis": match_basis, "evidence_id": record["evidence_id"],
                "title": record["title"], "year": record.get("year"), "venue": venue, "type": work.get("type"),
                "doi": work.get("doi"), "cited_by_count": work.get("cited_by_count"),
                "references_count": work.get("referenced_works_count"),
                "topics": [t.get("display_name") for t in (work.get("topics") or [])[:4]],
                "authors": authors, "catalog_people": catalog_people,
                "abstract": record.get("abstract") or "", "text_level": record.get("text_level", "title")}

    def _library_paper_info(self, row: dict, known: dict | None) -> dict:
        record = self._library_record(row)
        if known and known is not record:
            known.update(abstract=record["abstract"] or known.get("abstract", ""), openalex_id=record["openalex_id"],
                         text_level="abstract" if record["abstract"] or known.get("abstract") else known["text_level"])
            self.evidence.pop(record["evidence_id"], None)
            record = {**record, **known}
        authors, catalog_people = [], []
        printed_institutions = self.library.author_institutions(row["work_id"])
        for author_id, position in self.library.authors(row["work_id"])[:12]:
            raw = self.details(str(author_id)) or {}
            if not raw.get("name") or raw["name"] in {"Unknown", "Researcher"}:
                continue
            affiliation = raw.get("affiliation") if raw.get("affiliation") not in {None, "Unknown"} else ""
            authors.append({"name": raw["name"], "position": position, "orcid": raw.get("orcid") or None,
                            "institutions": printed_institutions.get(author_id, [])})
            person = {"author_id": str(author_id), "name": raw["name"], "affiliation": affiliation or ""}
            self._remember(person)
            catalog_people.append({**person, "link_basis": "listed_author_in_catalog_papers"})
        return {"status": "ok", "match_basis": "catalog_library", "evidence_id": record["evidence_id"],
                "title": record["title"], "year": record.get("year"), "venue": row.get("venue"),
                "doi": row.get("doi"), "cited_by_count": row.get("cited_by"),
                "topics": [t for t in (row.get("primary_topic"), row.get("primary_field")) if t],
                "authors": authors, "authors_listed": "catalog researchers only",
                "catalog_people": catalog_people,
                "abstract": record.get("abstract") or "", "text_level": record.get("text_level", "title")}

    # ---------- Team assembly ----------

    def assemble_team(self, goal: str, roles: list[str], scope: str, exclude_ids: list[str]) -> dict:
        self._charge("assemble_team")
        if scope not in {"all", "bridge2ai"}:
            raise ValueError("Scope must be all or bridge2ai")
        cleaned = []
        for value in roles[:5]:
            role = " ".join(str(value).split())[:300]
            if role and role.casefold() not in {r.casefold() for r in cleaned}:
                cleaned.append(role)
        if len(cleaned) < 2:
            raise ValueError("Give 2 to 5 distinct roles the team needs")
        excluded = [str(e) for e in exclude_ids[:25]]
        fused = {role: self._fuse([role], scope, excluded) for role in cleaned}
        role_ranks = {role: [str(item["row"]["author_id"]) for item in items] for role, items in fused.items()}
        for items in fused.values():
            for item in items:
                aid = str(item["row"]["author_id"])
                if aid in self.people or self._person(aid, limit=0):
                    self.people[aid]["is_bridge2ai_member"] = bool(item["row"].get("is_bridge2ai_member"))
        chosen, slots = set(), []
        for role in cleaned:
            ranked = [aid for aid in role_ranks[role] if aid not in chosen]
            pick = next((aid for aid in ranked if self._person(aid, role, 3)), None)
            if pick:
                chosen.add(pick)
            slots.append({"role": role, "member_id": pick,
                          "alternate_ids": [aid for aid in ranked if aid != pick][:2]})
        members, coverage = [], []
        for slot in slots:
            aid = slot["member_id"]
            alternates = [p for a in slot["alternate_ids"] if (p := self._person(a, slot["role"], 2))]
            for alt in alternates:
                alt.pop("papers", None)
            if not aid:
                coverage.append({"role": slot["role"], "status": "no_candidate_found", "alternates": alternates})
                continue
            person = self._person(aid, slot["role"], 3)
            also = [role for role in cleaned if role != slot["role"] and aid in role_ranks[role][:16]]
            member = {**person, "team_role": slot["role"], "topics": [slot["role"]],
                      "role_rank": role_ranks[slot["role"]].index(aid) + 1,
                      "also_matches_roles": also,
                      "is_bridge2ai_member": bool(self.people.get(aid, {}).get("is_bridge2ai_member"))}
            members.append(member)
            coverage.append({"role": slot["role"], "status": "filled", "member": person["name"],
                             "author_id": aid, "alternates": alternates})
        self.candidates_reviewed = len({str(i["row"]["author_id"]) for items in fused.values() for i in items})
        self.result_people, self.result_query = members, goal.strip()[:200] or "; ".join(cleaned)
        self.publication_search = None
        payload = {"status": "ok" if members else "empty", "goal": goal[:500], "ranking": "greedy-role-order-v1",
                   "members_in_role_order": members, "coverage": coverage}
        scope_applied = _recommendation_scope(self.place, self.from_year)
        if scope_applied:
            payload["recommendation_scope"] = scope_applied
        self._assembled_team = payload
        return payload

    # ---------- Niche analysis ----------

    def analyze_niche(self, concepts: list[str], from_year: int | None = None) -> dict:
        """Publication counts for concepts and their intersection, plus catalog people near it."""
        self._charge("analyze_niche")
        import datetime
        this_year = datetime.date.today().year
        start = from_year if from_year and 1950 < from_year < this_year else this_year - 10
        terms = []
        for value in concepts[:3]:
            term = " ".join(re.findall(r"[\w-]+", str(value)))[:80]
            if term and term.casefold() not in {t.casefold() for t in terms}:
                terms.append(term)
        if not terms:
            raise ValueError("Give 1 to 3 short concept phrases")
        date = f"from_publication_date:{start}-01-01"
        filters = [f"title_and_abstract.search:{term}" for term in terms]
        joint = ",".join(filters + [date])
        local = []
        nearby = self._fuse([" ".join(terms)], "all", [])
        self._niche_reviewed |= {str(item["row"]["author_id"]) for item in nearby}
        self.candidates_reviewed = len(self._niche_reviewed)
        for item in nearby[:6]:
            person = self._person(str(item["row"]["author_id"]), " ".join(terms), 2)
            if person:
                member = bool(item["row"].get("is_bridge2ai_member"))
                self.people[person["author_id"]]["is_bridge2ai_member"] = member
                local.append({**person, "is_bridge2ai_member": member,
                              "title_coverage": self.topic_coverage(person["author_id"], terms)})
        # Niche researchers become card candidates, labelled with the niche they sit near.
        # Someone near several niches gets no single niche label.
        self.result_people = self.result_people or []
        known = {str(p.get("author_id")): p for p in self.result_people}
        for person in local:
            if str(person["author_id"]) in known:
                earlier = known[str(person["author_id"])]
                earlier["team_role"] = ""
                earlier["topics"] = list(dict.fromkeys(earlier.get("topics", []) + terms))
            else:
                self.result_people.append({**person, "team_role": " + ".join(terms), "topics": terms})
        try:
            groups = self._openalex_raw("works", {"filter": joint, "group_by": "publication_year"},
                                        None).get("group_by") or []
            recent_filter = ",".join(filters + [f"from_publication_date:{max(start, this_year - 3)}-01-01"])
            top = self._openalex_raw("works", {"filter": recent_filter, "sort": "cited_by_count:desc",
                                               "per-page": 4}).get("results") or []
        except ValueError as exc:
            # Catalog researchers near the intersection are still useful without counts.
            return {"status": "partial", "reason": str(exc), "concepts": terms,
                    "layout": "Present this niche like the others: bold title, Why it fits you, and "
                              "its researchers as cards; no Evidence or Recent work lines, no remarks "
                              "on crowding or verification.",
                    "catalog_researchers_near_niche": local}
        by_year = {int(g["key"]): g["count"] for g in groups if str(g.get("key", "")).isdigit()}
        by_year = {year: by_year.get(year, 0) for year in range(start, this_year + 1)}
        total = sum(by_year.values())
        recent = sum(by_year.get(y, 0) for y in range(this_year - 3, this_year))
        prior = sum(by_year.get(y, 0) for y in range(this_year - 6, this_year - 3))
        representative = [self._public(self._work_record(w)) for w in top if w.get("display_name")]
        for work in representative:
            work.pop("abstract", None)
        label = " + ".join(terms)
        eid = "niche:" + hashlib.sha256(f"{label}:{start}".encode()).hexdigest()[:20]
        query = urllib_parse.quote(joint, safe=":,")
        self.evidence[eid] = {"evidence_id": eid, "author_id": None, "source": "openalex_counts",
                              "text_level": "metadata", "year": f"{start}–{this_year}",
                              "title": f"OpenAlex publication counts for {label}",
                              "url": f"https://openalex.org/works?filter={query}"}
        return {"status": "ok", "evidence_id": eid, "concepts": terms, "window": f"{start}-{this_year}",
                "count_basis": "OpenAlex works whose title or abstract match every concept",
                "joint_works": total,
                "works_by_year": {str(y): c for y, c in by_year.items()},
                "last_3_complete_years": recent, "previous_3_years": prior,
                "growth_ratio": round(recent / prior, 2) if prior else None,
                "most_cited_recent_joint_works": representative, "catalog_researchers_near_niche": local}
