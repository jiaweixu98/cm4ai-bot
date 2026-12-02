// Mirrored fields from the coauthor tool's filters and the Graph /api/explore request.
export function graphExploreFilters(search, choices, viewerId) {
  if (!search || search.coauthors_only !== true || !/^\d+$/.test(search.author_id)
      || !Number.isSafeInteger(Number(search.author_id)) || Number(search.author_id) <= 0) return null;
  const strings = (items, max) => Array.isArray(items)
    && items.every(item => typeof item === "string" && item.trim().length && item.length <= max);
  const shortText = (value, max) => value == null || (typeof value === "string" && value.length <= max);
  if ((search.topics != null && (!strings(search.topics, 200) || search.topics.length > 8)) ||
      (search.work_ids != null && !strings(search.work_ids, 600)) ||
      ![undefined, "author_catalog", "chat_background"].includes(search.publication_basis) ||
      ![undefined, "all", "any"].includes(search.topic_match) ||
      ![search.specialty, search.institution, search.geography].every(value => shortText(value, 200)) ||
      !shortText(search.publication_affiliation, 600)) return null;
  const {from_year: from, to_year: to} = search;
  if (![from, to].every(year => year == null || (Number.isInteger(year) && year >= 1800 && year <= 2100))
      || (from != null && to != null && from > to)) return null;

  const author = String(search.author_id);
  let works = search.work_ids ?? null;
  let affiliation = search.publication_affiliation || "all";
  if (author === String(viewerId) && search.publication_basis !== "author_catalog") {
    if (choices?.publicationScope === "selected") {
      const selected = (choices.selectedPapers || []).filter(p => String(p.author_id) === author).map(p => p.work_id);
      works = works === null ? selected : works.filter(work => selected.includes(work));
    }
    const current = choices?.publicationFilters?.find(f => String(f.author_id) === author)?.affiliation;
    if (current && current !== "all") {
      // Two differently restricted groups cannot be represented by one Graph filter.
      if (affiliation !== "all" && affiliation !== current) return null;
      affiliation = current;
    }
  }
  return {author_id:author, coauthors_only:true, topics:search.topics || [], topic_match:search.topic_match || "any",
    specialty:search.specialty || "", institution:search.institution || "", geography:search.geography || "",
    from_year:from ?? null, to_year:to ?? null, publication_affiliation:affiliation, work_ids:works,
    ...(search.publication_basis && {publication_basis:search.publication_basis})};
}
