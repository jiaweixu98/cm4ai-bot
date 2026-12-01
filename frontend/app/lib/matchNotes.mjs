export const titleOf = (paper) => String(typeof paper === 'string' ? paper : paper?.Title || paper?.title || '').trim();

const MAX_WORDS = 90;
const MAX_CHARS = 620;

function clip(text) {
  const words = text.split(/\s+/).filter(Boolean);
  let clipped = words.length > MAX_WORDS ? words.slice(0, MAX_WORDS).join(' ') : text;
  if (clipped.length > MAX_CHARS) clipped = clipped.slice(0, MAX_CHARS);
  if (clipped === text) return text;
  const sentenceEnd = clipped.search(/[.!?](?=[^.!?]*$)/);
  return sentenceEnd > 80 ? clipped.slice(0, sentenceEnd + 1) : `${clipped.replace(/\s+\S*$/, '')}.`;
}

export function fallbackNote(candidate, options = {}) {
  const papers = Array.isArray(candidate?.papers) ? candidate.papers : [];
  const index = papers.slice(0, 3).findIndex((paper) => titleOf(paper));
  const topic = index >= 0 ? titleOf(papers[index]) : '';
  let explanation;
  if (!topic) {
    explanation = '';
  } else {
    explanation = `Coauthored “${topic}”.`;
  }
  return {
    author_id: String(candidate.author_id),
    explanation,
    evidence_paper_index: index >= 0 ? index : null,
    source: 'fallback',
  };
}

export function validateNotes(candidates, payload, options = {}) {
  const rows = Array.isArray(payload?.results) ? payload.results : [];
  return candidates.map((candidate) => {
    const row = rows.find((item) => item && String(item.author_id) === String(candidate.author_id)) || null;
    const papers = Array.isArray(candidate?.papers) ? candidate.papers : [];
    let text = typeof row?.explanation === 'string' ? row.explanation.replace(/<[^>]+>/g, ' ').replace(/\s+/g, ' ').trim() : '';
    const suppliedIndex = row?.evidence_paper_index;
    const index = typeof suppliedIndex === 'number' || (typeof suppliedIndex === 'string' && suppliedIndex.trim())
      ? Number(suppliedIndex) : NaN;
    if (!Number.isInteger(index) || index < 0 || index > 2 || !titleOf(papers[index])) return fallbackNote(candidate, options);
    const words = text.split(/\s+/).filter(Boolean);
    if (!text || words.length < 8 || !Number.isInteger(index) || index < 0) {
      return fallbackNote(candidate, options);
    }
    return { author_id: String(candidate.author_id), explanation: clip(text), evidence_paper_index: index, source: 'llm' };
  });
}
