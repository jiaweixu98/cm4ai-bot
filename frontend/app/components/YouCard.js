import ResearchContextEditor from "./ResearchContextEditor";
import { useEffect, useRef, useState } from "react";
import { fetchAuthorDetails } from "../lib/api";
import { matrixApiPath } from "../lib/apiPath.mjs";

const affiliation = value => ["unknown", "affiliation unavailable"].includes(String(value || "").toLowerCase()) ? "" : value;
import { publicationKey as key, selectPublications, removePublication, useEligiblePublications } from "../lib/contextChoices.mjs";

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
  const paperList = useRef(null);
  const pageNavigation = useRef(false);
  const [loading, setLoading] = useState(false);
  const [retry, setRetry] = useState(0);
  const selected = (choices.selectedPapers || []).filter(p => linked && String(p.author_id) === String(aid));
  const publicationFilters = choices.publicationFilters || [];
  const publicationScope = choices.publicationScope || (selected.length ? "selected" : "eligible");
  const affiliationFilter = publicationFilters.find(f => String(f.author_id) === author)?.affiliation || 'all';
  const selectedKeys = new Set(selected.map(key));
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
        const controls = [...panel.current.querySelectorAll('button:not(:disabled),input,textarea,select,[tabindex="0"]')];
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
        setPage(result);
      } catch (e) { if (e.name !== "AbortError") setError(e.message); }
      finally { if (!controller.signal.aborted) setLoading(false); }
    }, 180);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [author, query, offset, affiliationFilter, retry]);

  useEffect(() => {
    if(page && !loading && pageNavigation.current) {
      paperList.current?.scrollIntoView({block:"start"});
      pageNavigation.current=false;
    }
  }, [page, loading]);

  const toggle = paper => {
    const ref = { author_id: pickerAuthor, work_id: paper.work_id, title: paper.title, year: paper.year };
    const next = selectedKeys.has(key(ref)) ? selected.filter(p => key(p) !== key(ref)) : [...selected, ref].slice(0, 8);
    onChoices(selectPublications(choices, next));
  };
  return <>
    <button className="context-scrim" type="button" aria-label="Close context panel" onClick={onClose} />
    <aside ref={panel} className="conversation-context" aria-label="Conversation context">
      <div className="context-panel-head"><h2>Conversation context</h2><button type="button" className="ghost-btn" onClick={onClose} aria-label="Close context">×</button></div>
      <div className="you-edit-body">
        {(details?.name || authorInfo?.name || seekerName) && <section><h3 className="context-section-label">Profile</h3>
          {linked ? <button className="you-name" type="button" onClick={() => onOpenProfile(aid)}>{details?.name || authorInfo?.name || seekerName}</button>
            : <p className="you-name">{seekerName}</p>}
          {affiliation(details?.affiliation) && <p className="you-affiliation">{details.affiliation}</p>}
        </section>}
        {linked && <fieldset className="context-publication-scope">
          <legend className="context-section-label">Use publications in this chat</legend>
          <label><input type="radio" name="publication-scope" checked={publicationScope === 'eligible'} onChange={() => onChoices(useEligiblePublications(choices))} />All matching publications</label>
          <label><input type="radio" name="publication-scope" checked={publicationScope === 'selected'} onChange={() => onChoices(selectPublications(choices, selected))} />Only the papers I choose</label>
          <p className="you-note" aria-live="polite">{publicationScope === 'selected'
            ? `${selected.length} of 8 papers selected.${selected.length ? ' Only these papers from your profile are available to this chat.' : ' None of your profile publications will be used until you choose a paper or switch to all matching publications.'}`
            : 'Publications from your profile matching the affiliation filter are available to this chat. Choose up to 8 papers below to limit the context.'}</p>
        </fieldset>}
        {!!selected.length && <section><h3 className="context-section-label">Selected publications</h3>
          <ul className="you-papers">{selected.map(p => <li className="you-paper-block" key={key(p)}><span className="you-paper-line">{p.title}{p.year && <small>{p.year}</small>}</span><button type="button" className="you-more" aria-label={`Remove ${p.title}`} onClick={() => onChoices(removePublication(choices,p))}>Remove</button></li>)}</ul>
        </section>}
        {!!authors.length && <section><h3 className="context-section-label">Your publications</h3>

          <label className="context-picker-label">Affiliation<select aria-label="Publication affiliation filter" disabled={loading} value={affiliationFilter} onChange={e => {setOffset(0);onChoices({...choices,publicationFilters:[...publicationFilters.filter(f => String(f.author_id)!==author),{author_id:author,affiliation:e.target.value}]});}}><option value="all">All publications</option>{(page?.filter_options || []).map(f => <option key={f.group_id} value={f.group_id}>{f.institution}</option>)}</select></label>
          <label className="context-picker-label">Search publications<input type="search" value={query} onChange={e => { setQuery(e.target.value); setOffset(0); }} /></label>
          {loading && <p className="you-note" role="status">Loading publications…</p>}
          {!loading && !error && page && page.papers.length === 0 && <p className="you-note" role="status">
            {query.trim() || affiliationFilter !== "all" ? "No publications match these filters." : "This linked profile does not have any publications in the current catalog."}</p>}
          <ul ref={paperList} className="you-papers" aria-busy={loading}>{!error && page?.papers?.map(p => <li key={p.work_id}><label className="you-paper-choice"><input type="checkbox" checked={selectedKeys.has(`${pickerAuthor}:${p.work_id}`)} disabled={loading || (selected.length >= 8 && !selectedKeys.has(`${pickerAuthor}:${p.work_id}`))} onChange={() => toggle(p)} /><span>{p.title}<small>{[p.year, p.journal].filter(Boolean).join(" · ")}{page.papers.some(other => other.work_id !== p.work_id && other.title === p.title) && p.work_id ? ` · ${p.work_id}` : ""}</small></span></label></li>)}</ul>
          {publicationScope === "selected" && <p className="you-note">{selected.length}/8 selected</p>}
          {page && <div className="context-pagination"><button className="you-more" type="button" disabled={loading || !offset} onClick={() => {pageNavigation.current=true;setOffset(Math.max(0, offset - 20));}}>Previous</button><span aria-live="polite">{loading ? "Loading…" : `${page.total ? (page.offset ?? offset) + 1 : 0}–${(page.offset ?? offset) + page.papers.length} of ${page.total}`}</span><button className="you-more" type="button" disabled={loading || Boolean(error) || offset + 20 >= page.total} onClick={() => {pageNavigation.current=true;setOffset(offset + 20);}}>Next</button></div>}
        </section>}
        {!linked && <section className="context-profile-info"><h3 className="context-section-label">Personal publications</h3>
          <p>This account has no linked research profile. You can use interests, people and attachments in this chat. To include your own publications, connect ORCID from your graph account.</p></section>}
        <ResearchContextEditor value={choices.personalContext} onChange={patch => onChoices(current => ({ ...current, personalContext: { ...current.personalContext, ...patch } }))} />
        {!!details?.topics?.length && <section><h3 className="context-section-label">Topics</h3><p className="you-note">{details.topics.join(" · ")}</p></section>}
        {!!livePeople.length && <section><h3 className="context-section-label">Selected people</h3><ul className="context-people">{livePeople.map(p => <li key={p.authorId}><button className="you-name" onClick={() => onOpenProfile(p.authorId)}>{p.name}</button>{affiliation(p.affiliation) && <p className="you-affiliation">{p.affiliation}</p>}</li>)}</ul></section>}
        {(workingContext.goal || workingContext.requirements?.length > 0) && <section><h3 className="context-section-label">Current focus</h3><p className="you-note">{workingContext.goal}</p><ul className="context-requirements">{workingContext.requirements?.map((r, i) => <li key={i}>{r}</li>)}</ul></section>}
        {!!attachments.length && <section><h3 className="context-section-label">Pending attachments</h3><ul className="context-requirements">{attachments.map(p => <li key={p.id}>{p.title || p.filename}</li>)}</ul></section>}
        {profileError && <p role="alert" className="you-note">{profileError} <button className="you-more" type="button" onClick={() => setProfileRetry(value => value + 1)}>Retry profile</button></p>}
        {error && <p role="alert" className="you-note">{error} <button className="you-more" type="button" onClick={() => setRetry(value => value + 1)}>Retry</button></p>}
      </div>
    </aside>
  </>;
}
