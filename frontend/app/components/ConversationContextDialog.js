import { IconClose } from "./icons";
import ResearchContextEditor from "./ResearchContextEditor";
import { useEffect, useMemo, useRef, useState } from "react";
import { fetchAuthorDetails } from "../lib/api";
import { matrixApiPath } from "../lib/apiPath.mjs";

import { publicationKey as key, selectPublications, removePublication, useEligiblePublications } from "../lib/contextChoices.mjs";

const affiliation = value => ["unknown", "affiliation unavailable"].includes(String(value || "").toLowerCase()) ? "" : value;

// Native dialogs constrain their own document. In an embedded chat, the
// browser can otherwise move focus into the graph when it reaches an edge.
function keepTabInDialog(event) {
  if (event.key !== "Tab") return;
  const controls = [...event.currentTarget.querySelectorAll("button, input, select, textarea, a[href], summary, [tabindex]")]
    .filter(element => {
      if (element.tabIndex < 0 || element.matches(":disabled") || !element.getClientRects().length) return false;
      const closedDetails = element.closest("details:not([open])");
      return !closedDetails || element === closedDetails.querySelector("summary");
    });
  const first = controls[0], last = controls.at(-1);
  const boundary = event.shiftKey ? first : last;
  if (document.activeElement === boundary) {
    event.preventDefault();
    (event.shiftKey ? last : first).focus();
  }
}

export default function ConversationContextDialog({ linked, aid, authorInfo, seekerName, choices, onChoices, onOpenProfile, people = [], workingContext = {}, attachments = [], onClose }) {
  const [details, setDetails] = useState(null);
  const [livePeople, setLivePeople] = useState([]);
  const [author, setAuthor] = useState(linked ? String(aid) : "");
  const [query, setQuery] = useState("");
  const [offset, setOffset] = useState(0);
  const [page, setPage] = useState(null);
  const [error, setError] = useState("");
  const [profileError, setProfileError] = useState("");
  const [profileRetry, setProfileRetry] = useState(0);
  const panel = useRef(null);
  const panelHeader = useRef(null);
  const paperList = useRef(null);
  const pageNavigation = useRef(false);
  const [reviewOpen, setReviewOpen] = useState(false);
  const [loading, setLoading] = useState(false);
  const [retry, setRetry] = useState(0);
  const selected = (choices.selectedPapers || []).filter(p => linked && String(p.author_id) === String(aid));
  const publicationFilters = choices.publicationFilters || [];
  const publicationScope = choices.publicationScope || (selected.length ? "selected" : "eligible");
  const affiliationFilter = publicationFilters.find(f => String(f.author_id) === author)?.affiliation || 'all';
  const selectedKeys = new Set(selected.map(key));
  const duplicateSelectedTitles = useMemo(() => {
    const seen = new Set(), duplicates = new Set();
    for (const paper of choices.selectedPapers || []) {
      if (!linked || String(paper.author_id) !== String(aid)) continue;
      if (seen.has(paper.title)) duplicates.add(paper.title);
      seen.add(paper.title);
    }
    return duplicates;
  }, [choices.selectedPapers, aid, linked]);
  const selectionMode = publicationScope === "selected";
  const hasPages = page && (page.offset > 0 || page.total > page.limit);
  const available = page && !loading && !error ? page.total : null;
  const scopeCount = selectionMode ? (selected.length ? `${selected.length} selected` : "No profile papers in use")
    : available == null ? "" : `${available} available`;
  const visibleWorks = new Set(page?.papers?.map(paper => paper.work_id));
  const hasOffscreenSelection = selected.some(paper => !visibleWorks.has(paper.work_id));

  const pickerAuthor = String(page?.author_id || author);
  const authors = linked ? [{authorId:String(aid),name:details?.name || authorInfo?.name || seekerName || "Your profile"}] : [];
  const authorKeys = authors.map(p => String(p.authorId)).join(',');
  useEffect(() => {
    if (!authors.some(p => String(p.authorId) === author)) {setAuthor(String(authors[0]?.authorId || ''));setOffset(0);}
  }, [authorKeys, author]);

  useEffect(() => {
    const dialog = panel.current;
    const trigger = document.activeElement;
    dialog.showModal();
    return () => {
      dialog.close();
      const target = trigger?.isConnected ? trigger : document.getElementById("chat-context-trigger");
      target?.focus({ preventScroll: true });
    };
  }, []);

  useEffect(() => {
    if (!linked) return;
    const controller = new AbortController();
    setProfileError("");setDetails(null);
    fetchAuthorDetails(aid, controller.signal).then(value => {if(!controller.signal.aborted) setDetails(value);})
      .catch(() => {if(!controller.signal.aborted) setProfileError("Profile could not be loaded.");});
    return () => controller.abort();
  }, [aid, linked, profileRetry]);

  const peopleKey = JSON.stringify(people.map(p => String(p.authorId)));
  useEffect(() => {
    const controller = new AbortController();
    setLivePeople([]);
    Promise.all(people.map(async person => {
      try { const live = await fetchAuthorDetails(person.authorId, controller.signal);
        return {...person, name: live.name, affiliation: live.affiliation || ''};
      } catch { return {...person, affiliation: ''}; }
    })).then(rows => {if(!controller.signal.aborted) setLivePeople(rows);});
    return () => controller.abort();
  }, [peopleKey]);

  useEffect(() => {
    if (!author) { setPage(null); setLoading(false); return; }
    const controller = new AbortController();
    setLoading(true); setError("");
    const timer = setTimeout(async () => {
      try {
        const params = new URLSearchParams({ q: query, offset: String(offset), limit: "20", affiliation: affiliationFilter });
        const response = await fetch(matrixApiPath(`/api/author/${encodeURIComponent(author)}/publications?${params}`), { signal: controller.signal, cache: "no-store" });
        if (!response.ok) throw new Error("Publications could not be loaded.");
        const result = await response.json();
        if (controller.signal.aborted) return;
        if (offset > 0 && offset >= result.total) {
          const lastOffset = Math.max(0, Math.floor((result.total - 1) / result.limit) * result.limit);
          setPage(null);
          setOffset(lastOffset);
          return;
        }
        setPage(result);
      } catch (e) { if (e.name !== "AbortError") setError(e.message); }
      finally { if (!controller.signal.aborted) setLoading(false); }
    }, 180);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [author, query, offset, affiliationFilter, retry]);

  useEffect(() => {
    if (page && !loading && pageNavigation.current && paperList.current && panelHeader.current) {
      const top = paperList.current.getBoundingClientRect().top;
      const headerBottom = panelHeader.current.getBoundingClientRect().bottom;
      panel.current.scrollTop += top - headerBottom - 8;
      paperList.current.querySelector('input:not(:disabled)')?.focus({preventScroll:true});
      pageNavigation.current = false;
    }
  }, [page, loading]);

  const toggle = paper => {
    const ref = { author_id: pickerAuthor, work_id: paper.work_id, title: paper.title, year: paper.year };
    const next = selectedKeys.has(key(ref)) ? selected.filter(p => key(p) !== key(ref)) : [...selected, ref];
    onChoices(selectPublications(choices, next));
  };
  const useAll = () => {
    setQuery("");
    setOffset(0);
    onChoices(useEligiblePublications(choices));
  };
  const openProfile = authorId => {
    onClose();
    onOpenProfile(authorId);
  };
  return (
    <dialog ref={panel} id="chat-context-dialog" className="conversation-context" aria-labelledby="chat-context-heading"
      onKeyDown={keepTabInDialog}
      onCancel={event => { event.preventDefault(); onClose(); }}
      onClick={event => {
        if (event.target !== panel.current) return;
        const {left, right, top, bottom} = panel.current.getBoundingClientRect();
        if (event.clientX < left || event.clientX > right || event.clientY < top || event.clientY > bottom) onClose();
      }}>
      <div className="context-panel-head" ref={panelHeader}>
        <h2 id="chat-context-heading">Conversation context</h2>
        <button type="button" className="ghost-btn" autoFocus onClick={onClose} aria-label="Close context"><IconClose /></button>
      </div>
      <div className="you-edit-body">
        {(details?.name || authorInfo?.name || seekerName) && <section><h3 className="context-section-label">Profile</h3>
          {linked ? <button className="you-name" type="button" onClick={() => openProfile(aid)}>{details?.name || authorInfo?.name || seekerName}</button>
            : <p className="you-name">{seekerName}</p>}
          {affiliation(details?.affiliation) && <p className="you-affiliation">{details.affiliation}</p>}
        </section>}
        {linked ? <section className="context-papers">
          <div className="paper-heading"><h3>Profile publications</h3><span role="status">{scopeCount}</span></div>
          <p className="context-scope-help" id="profile-publication-help">Choose which of your papers to bring into this chat. You can also ask to search the catalog for other publications.</p>
          <fieldset className="context-publication-scope" aria-label="Profile publications" aria-describedby="profile-publication-help">
            <label><input type="radio" name="publication-scope" checked={!selectionMode} onChange={useAll} />All matching publications</label>
            <label><input type="radio" name="publication-scope" checked={selectionMode} onChange={() => onChoices(selectPublications(choices, selected))} />Only the papers I choose</label>
          </fieldset>
          {((page?.filter_options?.length || 0) > 0 || affiliationFilter !== "all") &&
            <label className="context-picker-label">Affiliation<select aria-label="Publication affiliation filter" disabled={loading} value={affiliationFilter} onChange={e => {
              setOffset(0);
              onChoices({...choices, publicationFilters:[...publicationFilters.filter(f => String(f.author_id) !== author), {author_id:author,affiliation:e.target.value}]});
            }}><option value="all">All affiliations</option>{(page?.filter_options || []).map(f => <option key={f.group_id} value={f.group_id}>{f.institution}</option>)}</select></label>}
          {loading && <p className="you-note" role="status">Loading publications…</p>}
          {selectionMode && <>
            {(hasPages || query) && <label className="context-picker-label">Search publications<input type="search" value={query} onChange={e => {setQuery(e.target.value); setOffset(0);}} /></label>}
            {!loading && !error && available === 0 && <p role="status">{query.trim() || affiliationFilter !== "all" ? "No matching publications." : "This profile has no cataloged publications."}</p>}
            <ul ref={paperList} className="you-papers" aria-label="Choose publications" aria-busy={loading}>
              {!error && page?.papers?.map(p => <li key={p.work_id}>
                <label className="you-paper-choice"><input type="checkbox" checked={selectedKeys.has(`${pickerAuthor}:${p.work_id}`)} disabled={loading} onChange={() => toggle(p)} />
                  <span>{p.title}<small>{[p.year, p.journal].filter(Boolean).join(" · ")}{(p.has_duplicate_title || page.papers.some(other => other.work_id !== p.work_id && other.title === p.title)) && (p.doi || p.work_id) ? ` · ${String(p.doi || p.work_id).replace(/^https?:\/\/doi\.org\//i, "")}` : ""}</small></span></label>
              </li>)}
            </ul>
            {hasPages && <nav className="context-pagination" aria-label="Publication pages">
              <button className="you-more" type="button" disabled={loading || !offset} onClick={() => {pageNavigation.current=true; setOffset(Math.max(0,offset-20));}}>Previous</button>
              <span>{page.offset+1}–{page.offset+page.papers.length} of {page.total}</span>
              <button className="you-more" type="button" disabled={loading || Boolean(error) || offset+20>=page.total} onClick={() => {pageNavigation.current=true;setOffset(offset+20);}}>Next</button>
            </nav>}
            {selectionMode && hasOffscreenSelection && <details className="context-disclosure-list" onToggle={e => setReviewOpen(e.currentTarget.open)}><summary>Review selected papers</summary>
              {reviewOpen && <ul className="you-papers">{selected.map(p => {
                const identifier = duplicateSelectedTitles.has(p.title) ? String(p.work_id) : "";
                return <li className="you-paper-block" key={key(p)}><span>{p.title}
                  {identifier && <small>{[p.year, identifier].filter(Boolean).join(" · ")}</small>}</span>
                  <button className="you-more" type="button" aria-label={`Remove ${[p.title, identifier].filter(Boolean).join(", ")}`} onClick={() => onChoices(removePublication(choices,p))}>Remove</button>
                </li>;
              })}</ul>}</details>}
          </>}
        </section> : <section className="context-papers"><div className="paper-heading"><h3>Profile publications</h3></div>
          <p>No research profile linked. You can still search the catalog for papers and people.</p></section>}
        <ResearchContextEditor value={choices.personalContext} onChange={patch => onChoices(current => ({ ...current, personalContext: { ...current.personalContext, ...patch } }))} />

        {!!livePeople.length && <section><h3 className="context-section-label">Selected people</h3><ul className="context-people">{livePeople.map(p => <li key={p.authorId}><button className="you-name" onClick={() => openProfile(p.authorId)}>{p.name}</button>{affiliation(p.affiliation) && <p className="you-affiliation">{p.affiliation}</p>}</li>)}</ul></section>}
        {(workingContext.goal || workingContext.requirements?.length > 0) && <section><h3 className="context-section-label">Current focus</h3><p className="you-note">{workingContext.goal}</p><ul className="context-requirements">{workingContext.requirements?.map((r, i) => <li key={i}>{r}</li>)}</ul></section>}
        {!!attachments.length && <section><h3 className="context-section-label">Pending attachments</h3><ul className="context-requirements">{attachments.map(p => <li key={p.id}>{p.title || p.filename}</li>)}</ul></section>}
        {!!details?.topics?.length && <details className="context-explanation"><summary>Profile topics</summary>
          <p>{details.topics.join(" · ")}</p>
        </details>}
        {profileError && <p role="alert" className="you-note">{profileError} <button className="you-more" type="button" onClick={() => setProfileRetry(value => value + 1)}>Retry profile</button></p>}
        {error && <p role="alert" className="you-note">{error} <button className="you-more" type="button" onClick={() => setRetry(value => value + 1)}>Retry</button></p>}
      </div>
    </dialog>
  );
}
