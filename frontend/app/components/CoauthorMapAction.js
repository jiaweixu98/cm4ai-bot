export default function CoauthorMapAction({ filters, name, busy, disabled, onOpen }) {
  const years = filters.from_year && filters.to_year ? filters.from_year === filters.to_year
    ? String(filters.from_year) : `${filters.from_year}–${filters.to_year}`
    : filters.from_year ? `Since ${filters.from_year}` : filters.to_year ? `Through ${filters.to_year}` : "";
  const paperScope = filters.work_ids == null ? "" : `${filters.work_ids.length} selected ${filters.work_ids.length === 1 ? "paper" : "papers"}`;
  const detail = [name, years, ...filters.topics, filters.specialty, filters.institution, filters.geography,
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
