import { matrixApiPath } from "./apiPath.mjs";

// Next proxies application APIs to MATRIX_BACKEND_URL. Browsers never need the
// private backend address, including for people lookup and error reports.

function withMatrixAuth(headers = {}, authToken) {
  if (!authToken) return headers;
  return { ...headers, "x-matrix-user-token": authToken };
}

export async function fetchAuthor(aid, signal) {
  const res = await fetch(matrixApiPath(`/api/author/${encodeURIComponent(aid)}`), { signal });
  if (!res.ok) { const error = new Error("Author unavailable"); error.status = res.status; throw error; }
  return res.json();
}

export async function fetchAuthorDetails(aid, signal) {
  // Same-origin so Next can proxy to the backend. A cross-origin API base is not
  // reachable from every browser that can open this app.
  const res = await fetch(matrixApiPath(`/api/author/${encodeURIComponent(aid)}/details`), { signal });
  if (!res.ok) {
    const error = new Error("Author details unavailable");
    error.status = res.status;
    throw error;
  }
  return res.json();
}

// A confirmed missing author or paper may be removed. A failed read must be
// retried before the saved shortlist can be changed.
export async function validateShortlistCandidate(person, signal) {
  const authorId = String(person.author_id);
  let details;
  try {
    details = await fetchAuthorDetails(authorId, signal);
  } catch (error) {
    if (error.status === 404) return null;
    throw error;
  }
  const original = person.papers || [];
  const references = [];
  const legacyTitles = [];
  for (const paper of original) {
    const work = paper.work_id || paper.OpenAlexWork;
    if (work) references.push({ author_id: authorId, work_id: work });
    else legacyTitles.push(paper.title || paper.Title);
  }
  const response = await fetch(matrixApiPath("/api/context-publications/resolve"), {
    method: "POST", signal, headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ author_id: authorId, references, legacy_titles: legacyTitles }),
  });
  if (!response.ok) throw new Error("Publication validation failed");
  const { selected_publications: live } = await response.json();
  if (!Array.isArray(live)) throw new Error("Invalid publication response");
  const papers = original.flatMap(paper => {
    const work = paper.work_id || paper.OpenAlexWork;
    const match = live.find(row => work ? row.work_id === work : row.title === (paper.title || paper.Title));
    return match ? [{ ...paper, work_id: match.work_id, title: match.title, year: match.year }] : [];
  });
  return papers.length ? { ...person, name: details.name, affiliation: details.affiliation || "", papers } : null;
}

export async function searchPeopleByName(name, signal) {
  const query = String(name || "").trim();
  if (query.length < 2) return [];
  const params = new URLSearchParams({ name: query, limit: "8" });
  const res = await fetch(matrixApiPath(`/api/people?${params.toString()}`), { signal });
  if (!res.ok) throw new Error("People search is unavailable");
  const payload = await res.json();
  return Array.isArray(payload?.people) ? payload.people : [];
}

export async function generateQuery({ aid, userInput, currentQuery, pastQueries, priorInputs }) {
  const res = await fetch(matrixApiPath("/api/generate-query"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      aid,
      user_input: userInput,
      current_query: currentQuery || null,
      past_queries: pastQueries || [],
      prior_inputs: priorInputs || [],
    }),
  });
  if (!res.ok) throw new Error("Query generation failed");
  return res.json();
}

export async function checkConfirmation({ userText, currentQuery, priorInputs }) {
  const res = await fetch(matrixApiPath("/api/check-confirmation"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      user_text: userText,
      current_query: currentQuery,
      prior_inputs: priorInputs || [],
    }),
  });
  if (!res.ok) throw new Error("Confirmation check failed");
  return res.json();
}

export async function searchCandidates({
  aid,
  query,
  topK = 8,
  bridge2aiOnly = false,
  outsideNetwork = false,
  teamMemberIds = [],
  researchPlan = null,
  authToken,
  signal,
}) {
  // Same-origin Next route talks to the already-loaded MATRIX backend.
  const res = await fetch(matrixApiPath("/api/search-people"), {
    method: "POST",
    headers: withMatrixAuth({ "Content-Type": "application/json" }, authToken),
    signal,
    body: JSON.stringify({
      aid: aid || "unlinked",
      query,
      top_k: topK,
      bridge2ai_only: Boolean(bridge2aiOnly),
      outside_network: Boolean(outsideNetwork),
      team_member_ids: Array.isArray(teamMemberIds) ? teamMemberIds.map(String) : [],
      research_plan: researchPlan && typeof researchPlan === "object" ? researchPlan : null,
    }),
  });
  if (!res.ok) throw new Error("Search failed");
  return res.json();
}

export async function explainCandidates({
  aid,
  teamMemberIds,
  teamPeople,
  seekerPapers,
  query,
  intent,
  candidates,
  signal,
}) {
  const res = await fetch(matrixApiPath("/api/why-lines"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal: AbortSignal.any([...(signal ? [signal] : []), AbortSignal.timeout(37000)]),
    body: JSON.stringify({
      aid,
      team_member_ids: teamMemberIds,
      team_people: teamPeople || [],
      seeker_papers: seekerPapers || [],
      query,
      intent,
      candidates,
    }),
  });
  if (!res.ok) throw new Error("Match notes failed");
  return res.json();
}

export function rerankCandidates({ aid, query, candidates }, onBatch, onComplete, onError, signal) {
  const url = matrixApiPath("/api/rerank");
  fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    signal,
    body: JSON.stringify({ aid, query, candidates }),
  }).then((res) => {
    if (!res.ok || !res.body) {
      if (onError) onError({ error: `Rerank failed (${res.status})` });
      return;
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    function processLines(lines, eventState) {
      for (const line of lines) {
        if (line.startsWith("event:")) {
          eventState.eventType = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          eventState.dataStr = line.slice(5).trim();
        } else if (line.trim() === "" && eventState.dataStr) {
          try {
            const data = JSON.parse(eventState.dataStr);
            if (eventState.eventType === "batch" && onBatch) onBatch(data);
            else if (eventState.eventType === "complete" && onComplete) onComplete(data);
            else if (eventState.eventType === "error" && onError) onError(data);
          } catch (e) {
            // skip malformed
          }
          eventState.eventType = "";
          eventState.dataStr = "";
        }
      }
    }

    const eventState = { eventType: "", dataStr: "" };

    function read() {
      reader.read().then(({ done, value }) => {
        if (done) {
          // Flush remaining buffer when stream ends
          if (buffer.trim()) {
            const lines = buffer.split("\n");
            lines.push("");  // add empty line to trigger event dispatch
            processLines(lines, eventState);
          }
          return;
        }
        buffer += decoder.decode(value, { stream: true });
        const lines = buffer.split("\n");
        buffer = lines.pop() || "";
        processLines(lines, eventState);
        read();
      });
    }
    read();
  }).catch((err) => {
    if (err?.name === "AbortError") return;
    if (onError) onError({ error: err.message });
  });
}

export async function chatMessage({
  attachedContext = [],
  contextPersonIds = [],
  aid,
  userInput,
  conversationHistory,
  currentQuery,
  pastQueries,
  priorInputs,
  searchResults,
  searchPhase,
  intent,
  pendingResearchPlan = null,
  contextMode = null,
  contextChoices = null,
  workingContext = {},
  exploreFilters = null,
  chatSessionId = null,
  authToken,
  onStatus,
  signal,
}) {
  const res = await fetch(matrixApiPath("/api/chat-lite"), {
    method: "POST",
    headers: withMatrixAuth(
      { "Content-Type": "application/json", Accept: "text/event-stream, application/json" },
      authToken,
    ),
    signal,
    body: JSON.stringify({
      aid: aid || "unlinked",
      user_input: userInput,
      chat_session_id: chatSessionId || null,
      context_person_ids: contextPersonIds.map(String),
      attached_context: Array.isArray(attachedContext)
        ? attachedContext.map((text) => String(text || "").trim().slice(0, 6000)).filter(Boolean).slice(0, 5)
        : [],
      conversation_history: conversationHistory || [],
      current_query: currentQuery || null,
      past_queries: pastQueries || [],
      prior_inputs: priorInputs || [],
      search_results: searchResults || [],
      search_phase: searchPhase || null,
      intent: intent || null,
      context_mode: contextMode || null,
      context_choices: contextChoices && typeof contextChoices === "object" ? contextChoices : null,
      working_context: workingContext && typeof workingContext === "object" ? workingContext : {},
      explore_filters: exploreFilters,
      pending_research_plan: pendingResearchPlan && typeof pendingResearchPlan === "object"
        ? pendingResearchPlan
        : null,
    }),
  });
  if (res.ok && res.body && (res.headers.get("content-type") || "").includes("text/event-stream")) {
    return readChatStream(res.body, onStatus);
  }
  const payload = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(payload.error || "Chat is unavailable. Try again.");
  }
  return payload;
}

async function readChatStream(body, onStatus) {
  const reader = body.getReader();
  try {
    const decoder = new TextDecoder();
    let buffer = "";
    for (;;) {
      const { done, value } = await reader.read();
      buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = done ? "" : frames.pop() || "";
      for (const frame of frames) {
        let event = "message";
        const data = [];
        for (const line of frame.split(/\r?\n/)) {
          if (line.startsWith("event:")) event = line.slice(6).trim();
          else if (line.startsWith("data:")) data.push(line.slice(5).trimStart());
        }
        if (!data.length) continue;
        let parsed;
        try {
          parsed = JSON.parse(data.join("\n"));
        } catch {
          continue;
        }
        if (event === "status") onStatus?.(String(parsed.label || ""));
        else if (event === "result") return parsed;
        else if (event === "error") throw new Error(parsed.error || "Chat is unavailable. Try again.");
      }
      if (done) break;
    }
    throw new Error("Chat ended before an answer arrived. Try again.");
  } finally {
    // A result/error frame can arrive before the response body closes.
    // Cleanup must not replace the answer or the original failure.
    try { await reader.cancel(); } catch {}
    reader.releaseLock();
  }
}

export async function listChatSessions({ aid, intent, authToken, signal }) {
  const params = new URLSearchParams();
  if (aid !== undefined && aid !== null && String(aid).trim()) params.set("aid", String(aid));
  if (intent) params.set("intent", String(intent));
  const res = await fetch(matrixApiPath(`/api/chat-sessions?${params.toString()}`), {
    headers: withMatrixAuth({}, authToken),
    signal,
  });
  if (!res.ok) throw new Error("Session list request failed");
  return res.json();
}

export async function getChatSession({ sessionId, authToken, signal }) {
  const res = await fetch(matrixApiPath(`/api/chat-sessions/${encodeURIComponent(sessionId)}`), {
    headers: withMatrixAuth({}, authToken),
    signal,
  });
  if (!res.ok) throw new Error("Session fetch failed");
  return res.json();
}

export async function createChatSession({ aid, focalAuthorName, messages, state, authToken }) {
  const res = await fetch(matrixApiPath("/api/chat-sessions"), {
    method: "POST",
    signal: AbortSignal.timeout(8000),
    headers: withMatrixAuth({ "Content-Type": "application/json" }, authToken),
    body: JSON.stringify({
      aid,
      focal_author_name: focalAuthorName || "",
      messages: messages || [],
      state: state || {},
    }),
  });
  if (!res.ok) throw new Error("Session creation failed");
  return res.json();
}

export async function saveChatSession({ sessionId, aid, focalAuthorName, messages, state, authToken, expectedRevision }) {
  const body = JSON.stringify({
    aid,
    expected_revision: expectedRevision,
    focal_author_name: focalAuthorName || "",
    messages: messages || [],
    state: state || {},
  });
  const res = await fetch(matrixApiPath(`/api/chat-sessions/${encodeURIComponent(sessionId)}`), {
    method: "PUT",
    signal: AbortSignal.timeout(8000),
    // Small saves can finish after an iframe closes. Larger histories are flushed
    // before in-app navigation rather than exceeding fetch's keepalive budget.
    keepalive: new TextEncoder().encode(body).byteLength <= 60_000,
    headers: withMatrixAuth({ "Content-Type": "application/json" }, authToken),
    body,
  });
  if (!res.ok) {
    const payload = await res.json().catch(() => ({}));
    const error = new Error(payload.detail || "Session save failed");
    error.status = res.status;
    throw error;
  }
  return res.json();
}

export async function fetchGraphPath(aid, collaboratorId) {
  const res = await fetch(matrixApiPath(`/api/graph-path/${aid}/${collaboratorId}`));
  if (!res.ok) throw new Error("Graph path fetch failed");
  return res.json();
}

export async function submitErrorReport({
  project = "cm4ai-bot",
  page,
  reportFolder = "matrix_error",
  feedback,
  context = {},
  currentUrl,
  userAgent,
}) {
  const payload = {
    project,
    page,
    report_folder: reportFolder,
    feedback,
    context,
    current_url: currentUrl || null,
    user_agent: userAgent || null,
  };

  // Next forwards this request to the configured Graph report endpoint.
  const response = await fetch(matrixApiPath("/api/report-error"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  if (response.ok) return response.json();
  throw new Error(`Error report submission failed (${response.status})`);
}

export async function removeChatSession({ sessionId, authToken }) {
  const response = await fetch(matrixApiPath(`/api/chat-sessions/${encodeURIComponent(sessionId)}`), {
    method: "DELETE", headers: withMatrixAuth({}, authToken), signal: AbortSignal.timeout(8000),
  });
  if (!response.ok) throw new Error("Could not remove this chat.");
  return response.json();
}
