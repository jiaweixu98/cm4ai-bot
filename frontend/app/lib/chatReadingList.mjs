const paperSources = new Set(["local_catalog", "catalog_library", "openalex"]);

function singleLine(value) {
  return typeof value === "string" ? value.replace(/[\s\u0000-\u001f\u007f]+/gu, " ").trim() : "";
}

function publicationLink(value) {
  const text = singleLine(value);
  const bareDoi = /^10\.\d{4,9}\/\S+$/i.test(text);
  try {
    const url = new URL(bareDoi ? "https://doi.org/" + text : text);
    if (!["https:", "http:"].includes(url.protocol) || url.username || url.password) return null;
    const host = url.hostname.toLowerCase();
    let doi = "";
    if (["doi.org", "dx.doi.org"].includes(host)) {
      const path = decodeURIComponent(url.pathname.slice(1));
      if (/^10\.\d{4,9}\/\S+$/i.test(path)) doi = path;
    }
    const knownPaper = Boolean(doi) || (host === "openalex.org" && /^\/W\d+\/?$/i.test(url.pathname))
      || (host === "pubmed.ncbi.nlm.nih.gov" && /^\/\d+\/?$/.test(url.pathname));
    url.hash = "";
    const key = doi ? "doi:" + doi.toLowerCase() : url.href.replace(/\/$/, "");
    return { url: url.href, key, doi, knownPaper };
  } catch {
    return null;
  }
}

export function citedPapers(messages) {
  const entries = [];
  const workByLink = new Map();
  for (const [turn, message] of messages.entries()) {
    if (message?.role !== "assistant" || !Array.isArray(message.citations)) continue;
    for (const citation of message.citations) {
      const title = singleLine(citation?.title);
      if (!title) continue;
      const link = publicationLink(citation.url);
      // Older conversations sometimes contain only a title and a publication URL.
      if (!paperSources.has(citation.source) && (citation.source || !link?.knownPaper)) continue;
      const year = /^\d{4}$/.test(String(citation.year)) ? String(citation.year) : "";
      const titleKey = JSON.stringify([title.toLowerCase().normalize("NFC"), year]);
      // Work IDs shared by the library and OpenAlex identify a publication. In
      // contrast, the local paper: ID includes the author and is not a work ID.
      const work = /^(catalog_library|openalex)$/.test(citation.source) && /^work:[a-f0-9]{20}$/.test(citation.evidence_id)
        ? citation.evidence_id : "";
      if (link && work) workByLink.set(link.key, work);
      entries.push({ title, year, titleKey, link, work, turn });
    }
  }

  const keysByTitle = new Map();
  for (const entry of entries) {
    entry.id = entry.link ? workByLink.get(entry.link.key) || entry.link.key : entry.work;
    if (!entry.id) continue;
    if (!keysByTitle.has(entry.titleKey)) keysByTitle.set(entry.titleKey, new Set());
    keysByTitle.get(entry.titleKey).add(entry.id);
  }

  const papers = new Map();
  for (const { title, year, titleKey, link, turn, id } of entries) {
    const matches = keysByTitle.get(titleKey);
    // A title-only record can inherit an identifier only when the match is unique.
    const key = id || (matches?.size === 1 ? matches.values().next().value : titleKey);
    const paper = papers.get(key) ?? { key, title, year, url: "", doi: "", replies: 0, lastTurn: -1 };
    if (link && (!paper.url || (link.doi && !paper.doi))) Object.assign(paper, { url: link.url, doi: link.doi });
    if (!paper.year) paper.year = year;
    if (paper.lastTurn !== turn) {
      paper.replies += 1;
      paper.lastTurn = turn;
    }
    papers.set(key, paper);
  }
  return Array.from(papers.values(), ({ lastTurn, ...paper }) => paper);
}

export function makeReadingListRis(papers) {
  const records = papers.map(({ title, year, url, doi }) => [
    "TY  - GEN", "TI  - " + singleLine(title),
    year && "PY  - " + year, doi && "DO  - " + singleLine(doi),
    url && "UR  - " + singleLine(url), "ER  - ",
  ].filter(Boolean).join("\r\n"));
  return records.length ? records.join("\r\n\r\n") + "\r\n" : "";
}
