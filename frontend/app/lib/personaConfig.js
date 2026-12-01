export const UNLINKED_AID = "unlinked";

export function parsePersonaIntent(value) {
  return value === "mentor" ? "mentor" : "collaborator";
}

export function inferPersonaIntent(value, fallback = "collaborator") {
  const text = String(value || "").toLowerCase();
  const mentorSignals = [
    /\bmentor(?:ship)?\b/,
    /\b(advisor|adviser|supervisor|professor)\b/,
    /\blearn (?:from|with|about)\b/,
    /\bhelp me learn\b/,
    /\b(guidance|coaching|training)\b/,
    /\bwho (?:can|should) i (?:learn from|ask)\b/,
  ];
  const collaboratorSignals = [
    /\b(collaborator|collaboration|co-?investigator|partner)\b/,
    /\b(build|form|strengthen|complete) (?:a |my |our )?team\b/,
    /\b(team member|team[- ]building|research team)\b/,
    /\b(expert|expertise|specialist) (?:in|for)\b/,
    /\b(missing skill|capability|complementary)\b/,
    /\bwho (?:can|could) (?:join|complement|add to)\b/,
  ];
  const mentorScore = mentorSignals.reduce((score, pattern) => score + Number(pattern.test(text)), 0);
  const collaboratorScore = collaboratorSignals.reduce((score, pattern) => score + Number(pattern.test(text)), 0);
  if (mentorScore > collaboratorScore) return "mentor";
  if (collaboratorScore > mentorScore) return "collaborator";
  return fallback === "mentor" ? "mentor" : "collaborator";
}

export function parseAidParam(value) {
  const aid = String(value || "").trim();
  if (!aid || aid.toLowerCase() === UNLINKED_AID) return UNLINKED_AID;
  return aid;
}

export function paperTitle(paper) {
  if (typeof paper === 'string') return paper;
  return paper?.Title || paper?.title || "Untitled";
}

export function paperMeta(paper) {
  const venue = paper?.Venue || paper?.journal || paper?.venue || "";
  const year = paper?.PubYear || paper?.year || "";
  return [venue, year].filter(Boolean).join(", ");
}
