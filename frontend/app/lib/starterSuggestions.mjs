import { ownPublicationChoices } from "./contextChoices.mjs";
import { matrixApiPath } from "./apiPath.mjs";

export const starterKeys = ["mentor", "team", "niche", "coauthors", "collaborator", "audience"];

function clean(values, limit) {
  return [...new Set(values.filter(value => typeof value === "string")
    .map(value => value.trim().slice(0, limit)).filter(Boolean))].slice(0, 8);
}

export function starterInput({ aid, linked, choices, people, personIds }) {
  const own = ownPublicationChoices(choices, aid);
  const personal = choices.personalContext || {};
  const topics = Array.isArray(personal.topics) ? personal.topics : String(personal.interests || "").split(";");
  const selected = own.publicationScope === "selected";
  const included = new Set(personIds.map(String));
  const interests = personal.useInterests === false ? [] : clean(topics, 200);
  const titles = selected ? own.selectedPapers.map(p => p.title).filter(Boolean) : [];
  const sampleTitles = titles.length <= 8 ? titles : Array.from({length:8}, (_,i) => titles[Math.round(i*(titles.length-1)/7)]);
  const context = {
    interests, people: clean(people.filter(p => included.has(String(p.authorId))).map(p => p.name), 200),
    linked, publication_scope: selected ? "selected" : "eligible",
    paper_titles: linked ? clean(sampleTitles, 500) : [],
    ...(linked && selected ? {selected_paper_count: own.selectedPapers.length} : {}),
  };
  // For a linked user without interests, a small sample of eligible titles makes
  // their opening questions specific. An explicit empty selection stays empty.
  const sample = linked && !selected && !interests.length ? {
    author: String(aid), affiliation: own.publicationFilters[0]?.affiliation || "all",
  } : null;
  return {context, sample};
}

export async function fetchStarterSuggestions(input, token, signal) {
  let context = input.context;
  if (input.sample) {
    const params = new URLSearchParams({ offset: "0", limit: "3", affiliation: input.sample.affiliation });
    const path = "/api/author/" + encodeURIComponent(input.sample.author) + "/publications?" + params;
    try {
      const response = await fetch(matrixApiPath(path), {signal: AbortSignal.any([signal, AbortSignal.timeout(3000)]), cache:"no-store"});
      if (response.ok) {
        const data = await response.json();
        context = {...context, paper_titles: clean((data.papers || []).map(p => p.title), 500).slice(0, 3)};
      }
    } catch (error) {
      if (signal.aborted) throw error;
      // A delayed publication catalog does not prevent questions based on the other context.
    }
  }
  const response = await fetch(matrixApiPath("/api/conversation-starters"), {
    method: "POST", cache: "no-store", signal: AbortSignal.any([signal, AbortSignal.timeout(21000)]),
    headers: {"Content-Type":"application/json", "x-matrix-user-token":token}, body: JSON.stringify(context),
  });
  if (!response.ok) throw new Error("Personalized suggestions unavailable");
  const {workflows} = await response.json();
  if (!starterKeys.every(key => workflows?.[key]?.description?.trim() && workflows[key]?.question?.trim())) {
    throw new Error("Incomplete personalized suggestions");
  }
  return workflows;
}
