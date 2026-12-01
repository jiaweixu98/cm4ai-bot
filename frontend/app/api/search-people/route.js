import { chatBackendUrl } from "../../../server/upstreams.mjs";
const BACKEND = chatBackendUrl();

function asCandidate(row) {
  const authorId = String(row?.author_id ?? row?.authorId ?? "").trim();
  if (!authorId) return null;
  return {
    author_id: authorId,
    name: String(row?.name || "").trim() || `Researcher ${authorId}`,
    affiliation: String(row?.affiliation || "").trim() || "Affiliation unavailable",
    is_bridge2ai_member: Boolean(row?.is_bridge2ai_member ?? row?.isBridge2AiMember),
    retrieval_score: Number(row?.retrieval_score ?? row?.score ?? row?.similarity ?? 0) || 0,
    hops: row?.hops,
    mutual_coauthors: Array.isArray(row?.mutual_coauthors) ? row.mutual_coauthors : [],
    papers: Array.isArray(row?.papers) ? row.papers.slice(0, 3) : [],
  };
}

async function enrichPapers(candidate, signal) {
  if (candidate.papers.length > 0) return candidate;
  try {
    const response = await fetch(`${BACKEND}/api/author/${encodeURIComponent(candidate.author_id)}/details`, {
      cache: "no-store", signal,
    });
    if (!response.ok) return candidate;
    const details = await response.json();
    const papers = Array.isArray(details?.papers) ? details.papers.slice(0, 3) : [];
    return { ...candidate, papers };
  } catch {
    return candidate;
  }
}

export async function POST(request) {
  try {
    const body = await request.json();
    const token = request.headers.get("x-matrix-user-token");
    const authHeaders = token ? { "x-matrix-user-token": token } : {};
    const query = String(body.query || "").trim();
    const aid = String(body.aid || "unlinked");
    const topK = Math.max(1, Math.min(10, Number(body.top_k) || 8));
    const bridge2aiOnly = Boolean(body.bridge2ai_only);
    const teamMemberIds = Array.isArray(body.team_member_ids)
      ? body.team_member_ids.map(String).filter(Boolean).slice(0, 25)
      : [];
    const researchPlan = body.research_plan && typeof body.research_plan === "object"
      ? body.research_plan
      : null;
    if (!query) {
      return Response.json({ error: "query is required" }, { status: 400 });
    }

    const path = bridge2aiOnly ? "/api/search" : "/api/search-outside-network";
    const upstream = await fetch(BACKEND + path, {
      method: "POST",
      headers: { "Content-Type": "application/json", ...authHeaders },
      signal: request.signal,
      cache: "no-store",
      body: JSON.stringify({ aid, query, top_k: topK, team_member_ids: teamMemberIds, research_plan: researchPlan,
        ...(bridge2aiOnly ? { bridge2ai_only: true, outside_network: false } : {}) }),
    });
    if (!upstream.ok) {
      if (upstream.status === 429) {
        const retry = upstream.headers.get("Retry-After");
        return Response.json({ error: "Researcher search is busy. Please retry shortly." },
          { status: 429, headers: retry ? { "Retry-After": retry } : {} });
      }
      return Response.json({ error: bridge2aiOnly ? "Mentor search is unavailable" : "Collaborator search is unavailable" },
        { status: upstream.status });
    }
    const payload = await upstream.json().catch(() => ({}));
    const rows = payload.candidates || [];
    const candidates = (
      await Promise.all((Array.isArray(rows) ? rows : []).map(asCandidate).filter(Boolean).map(row => enrichPapers(row, request.signal)))
    ).slice(0, topK);
    return Response.json({ candidates: candidates.map((candidate) => ({ ...candidate, search_basis: 'research_need' })), total: candidates.length });
  } catch (error) {
    if (request.signal.aborted) return Response.json({ error: "Search cancelled" }, { status: 499 });
    console.error("search-people failed:", error);
    return Response.json({ error: "Search failed" }, { status: 500 });
  }
}
