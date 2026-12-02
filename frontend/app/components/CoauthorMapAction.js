import { useEffect, useState } from "react";
import { fetchAuthor } from "../lib/api";

export default function CoauthorMapAction({ filters, name, busy, disabled, onOpen }) {
  const authorId = String(filters.author_id);
  const knownName = name?.trim();
  const [profile, setProfile] = useState(null);
  useEffect(() => {
    if (knownName) return;
    const controller = new AbortController();
    fetchAuthor(authorId, controller.signal).then(author => {
      if (!controller.signal.aborted && String(author.id) === authorId && author.name?.trim()) {
        setProfile({id: authorId, name: author.name.trim()});
      }
    }).catch(() => {
      // The handoff uses the search filters even if the profile cannot be read.
    });
    return () => controller.abort();
  }, [authorId, knownName]);
  const focalName = knownName || (profile?.id === authorId ? profile.name : "");
  const years = filters.from_year && filters.to_year ? filters.from_year === filters.to_year
    ? String(filters.from_year) : `${filters.from_year}–${filters.to_year}`
    : filters.from_year ? `Since ${filters.from_year}` : filters.to_year ? `Through ${filters.to_year}` : "";
  const paperScope = filters.work_ids == null ? "" : `${filters.work_ids.length} selected ${filters.work_ids.length === 1 ? "paper" : "papers"}`;
  const detail = [focalName, years, ...filters.topics, filters.specialty, filters.institution, filters.geography,
    filters.publication_affiliation !== "all" && filters.publication_affiliation, paperScope].filter(Boolean).join(" · ");
  return (
    <button type="button" className="coauthor-map-action" onClick={onOpen} disabled={disabled || busy}>
      <span className="map-symbol" aria-hidden="true">⌖</span>
      <span><strong>{busy ? "Saving chat…" : "Show coauthors on map"}</strong>
        <small>{detail || "Recorded coauthors from this search"}</small></span>
      <span className="map-arrow" aria-hidden="true">→</span>
    </button>
  );
}
