import ResearchContextEditor from "./ResearchContextEditor";
import { useEffect, useMemo, useRef, useState } from "react";
import { fetchAuthorDetails } from "../lib/api";
import { matrixApiPath } from "../lib/apiPath.mjs";

import { publicationKey as key, selectPublications, removePublication, useEligiblePublications } from "../lib/contextChoices.mjs";

const affiliation = value => ["unknown", "affiliation unavailable"].includes(String(value || "").toLowerCase()) ? "" : value;

export default function YouCard({ linked, aid, authorInfo, seekerName, choices, onChoices, onOpenProfile, people = [], workingContext = {}, attachments = [], onClose }) {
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
  const interests = choices.personalContext?.useInterests === false ? [] : choices.personalContext?.topics || [];

  const pickerAuthor = String(page?.author_id || author);
  const authors = linked ? [{authorId:String(aid),name:details?.name || authorInfo?.name || seekerName || "Your profile"}] : [];
  const authorKeys = authors.map(p => String(p.authorId)).join(',');
  useEffect(() => {
    if (!authors.some(p => String(p.authorId) === author)) {setAuthor(String(authors[0]?.authorId || ''));setOffset(0);}
  }, [authorKeys, author]);

  useEffect(() => {
    const previous = document.activeElement;
    panel.current?.querySelector("button")?.focus();
    const close = event => {
      if (event.key === "Escape") onClose();
      if (event.key === "Tab" && window.innerWidth <= 960) {
        const controls = [...panel.current.querySelectorAll('button, input, textarea, select, a[href], summary, [tabindex="0"]')]
          .filter(element => !element.disabled && element.tabIndex >= 0 && element.getClientRects().length > 0);
        const first = controls[0], last = controls[controls.length - 1];
        if (event.shiftKey && document.activeElement === first) { event.preventDefault(); last?.focus(); }
        if (!event.shiftKey && document.activeElement === last) { event.preventDefault(); first?.focus(); }
      }
    };
    document.addEventListener("keydown", close);
    return () => { document.removeEventListener("keydown", close); previous?.focus?.(); };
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
  return <>
    <button className="context-scrim" type="button" aria-label="Close context panel" onClick={onClose} />
    <aside ref={panel} className="conversation-context" aria-label="Conversation context">
      <div className="context-panel-head" ref={panelHeader}><h2>Conversation context</h2><button type="button" className="ghost-btn" onClick={onClose} aria-label="Close context">×</button></div>
      <div className="you-edit-body">
        {(details?.name || authorInfo?.name || seekerName) && <section><h3 className="context-section-label">Profile</h3>
          {linked ? <button className="you-name" type="button" onClick={() => onOpenProfile(aid)}>{details?.name || authorInfo?.name || seekerName}</button>
            : <p className="you-name">{seekerName}</p>}
          {affiliation(details?.affiliation) && <p className="you-affiliation">{details.affiliation}</p>}
        </section>}
        {linked ? <section className="context-papers">
          <div className="paper-heading"><h3>Publications</h3><span role="status">{scopeCount}</span></div>
          <fieldset className="context-publication-scope" aria-label="Use publications in this chat">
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
        </section> : <section className="context-papers"><div className="paper-heading"><h3>Publications</h3></div>
          <p>No research profile linked.</p></section>}
        <ResearchContextEditor value={choices.personalContext} onChange={patch => onChoices(current => ({ ...current, personalContext: { ...current.personalContext, ...patch } }))} />

        {!!livePeople.length && <section><h3 className="context-section-label">Selected people</h3><ul className="context-people">{livePeople.map(p => <li key={p.authorId}><button className="you-name" onClick={() => onOpenProfile(p.authorId)}>{p.name}</button>{affiliation(p.affiliation) && <p className="you-affiliation">{p.affiliation}</p>}</li>)}</ul></section>}
        {(workingContext.goal || workingContext.requirements?.length > 0) && <section><h3 className="context-section-label">Current focus</h3><p className="you-note">{workingContext.goal}</p><ul className="context-requirements">{workingContext.requirements?.map((r, i) => <li key={i}>{r}</li>)}</ul></section>}
        {!!attachments.length && <section><h3 className="context-section-label">Pending attachments</h3><ul className="context-requirements">{attachments.map(p => <li key={p.id}>{p.title || p.filename}</li>)}</ul></section>}
        <details className="context-explanation"><summary>What can Chat use?</summary>
          <p>{!linked ? "There are no personal publications linked to this account." : !selectionMode ? "I can look for relevant evidence across all matching papers in your profile." : selected.length === 0 ? "I will leave your profile publications out of this chat." : `I can look for evidence in the ${selected.length === 1 ? "one paper" : selected.length + " papers"} you chose.`}
            {interests.length ? " Your enabled research interests can guide suggestions." : ""}
            {people.length ? ` You have included ${people.length} ${people.length === 1 ? "person" : "people"} in this chat.` : ""}
            {attachments.length ? " Your attached documents are available when you send them." : ""}</p>
          {!!details?.topics?.length && <p>Profile topics: {details.topics.join(" · ")}</p>}
        </details>
        {profileError && <p role="alert" className="you-note">{profileError} <button className="you-more" type="button" onClick={() => setProfileRetry(value => value + 1)}>Retry profile</button></p>}
        {error && <p role="alert" className="you-note">{error} <button className="you-more" type="button" onClick={() => setRetry(value => value + 1)}>Retry</button></p>}
      </div>
    </aside>
  </>;
}
