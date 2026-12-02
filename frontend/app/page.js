"use client";

import { useState, useEffect, useRef, useCallback, useMemo } from "react";
import {
  fetchAuthor,
  validateShortlistCandidate,
  chatMessage,
  createChatSession,
  getChatSession,
  listChatSessions,
  searchCandidates,
  explainCandidates,
  saveChatSession,
  removeChatSession,
  submitErrorReport,
} from "./lib/api";
import { loadResearchContext, EMPTY_RESEARCH_CONTEXT, topicContext } from "./lib/researchContext.mjs";
import { graphExploreFilters } from "./lib/graphExplore.mjs";
import { conversationFollowUps } from "./lib/conversationFollowUps.mjs";
import { httpReadError, retryStartupRead, STARTUP_DEADLINE_MS } from "./lib/startupRead.mjs";
import { bootstrapGraphSession } from "./lib/graphSession.mjs";
import { starterInput } from "./lib/starterSuggestions.mjs";
import { useStarterSuggestions } from "./lib/useStarterSuggestions";
import { contextStarters } from "./lib/contextStarters.mjs";
import { contextChoicesForRequest, ownPublicationChoices, MAX_CONTEXT_PEOPLE } from "./lib/contextChoices.mjs";
import { accountSavedPeople } from "./lib/savedPeople.mjs";
import { BRIDGE_MSG, inBridgeIframe, isBridgeOrigin, postToBridge } from "./lib/bridgeHost";
import {
  UNLINKED_AID,
  inferPersonaIntent,
  parseAidParam,
  parsePersonaIntent,
} from "./lib/personaConfig";
import {
  RESULT_LIMIT,
  AGENT_RESULT_LIMIT,
  normalizeMessage,
} from "./lib/matrixUi";
import { MAX_ATTACHED_FILES, readAttachedFiles } from "./lib/attachedPapers";
import ChatStartup from "./components/ChatStartup";
import CoauthorMapAction from "./components/CoauthorMapAction";
import FocalAuthorBar from "./components/FocalAuthorBar";
import HistorySidebar from "./components/HistorySidebar";
import ConversationContextDialog from "./components/ConversationContextDialog";
import { matrixApiPath } from "./lib/apiPath.mjs";
import ChatPane from "./components/ChatPane";
import ResultsWorkspace from "./components/ResultsWorkspace";
import ExitChatDialog from "./components/ExitChatDialog";
import ConfirmPopover from "./components/ConfirmPopover";
import ReportModal from "./components/ReportModal";

const PHASE = {
  IDLE: "idle",
  GENERATING: "generating",
  AWAITING_CONFIRM: "confirm",
  SEARCHING: "searching",
  RERANKING: "explaining",
  DONE: "done",
};

const SESSION_TOKEN_STORAGE_KEY = "matrix_user_token";
const RAIL_STORAGE_KEY = "matrix_history_rail";
const MOBILE_RAIL_STORAGE_KEY = "matrix_history_overlay";
const NARROW_LAYOUT_QUERY = "(max-width: 720px)";

function sessionFingerprint(messages, state) {
  const source = JSON.stringify({ messages: Array.isArray(messages) ? messages : [], state: state || {} });
  let hash = 2166136261;
  for (let index = 0; index < source.length; index += 1) {
    hash ^= source.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }
  return (hash >>> 0).toString(16);
}

function hasUserMessage(messages) {
  return (Array.isArray(messages) ? messages : []).some((message) => message?.role === "user" && String(message?.content || "").trim());
}

function shortlistReferences(people) {
  return people.map(person => [String(person.author_id), (person.papers || []).map(
    paper => paper.work_id || paper.OpenAlexWork || paper.title || paper.Title
  )]);
}

export default function Home() {
  const [aid, setAid] = useState(UNLINKED_AID);
  const [intent, setIntent] = useState("collaborator");
  const [searchIntent, setSearchIntent] = useState("collaborator");
  const [embedded, setEmbedded] = useState(false);
  const [uiReady, setUiReady] = useState(false);
  const [reconnecting, setReconnecting] = useState(false);
  const [startupError, setStartupError] = useState("");
  const [startupAttempt, setStartupAttempt] = useState(0);
  const [authorInfo, setAuthorInfo] = useState(null);
  const [seekerName, setSeekerName] = useState("");
  const [matrixUserToken, setMatrixUserToken] = useState("");
  const [followUps, setFollowUps] = useState([]);
  const [savedPeople, setSavedPeople] = useState([]);
  const [savedPeopleReady, setSavedPeopleReady] = useState(false);
  const [contextPersonIds, setContextPersonIds] = useState([]);
  const [graphContextPeople, setGraphContextPeople] = useState([]);
  const [graphHandoffPersonId, setGraphHandoffPersonId] = useState(null);
  const [attachedPapers, setAttachedPapers] = useState([]);
  const [readingAttachments, setReadingAttachments] = useState(false);
  const [attachmentNotice, setAttachmentNotice] = useState("");
  const [savedSyncNotice, setSavedSyncNotice] = useState("");
  const [profileNotice, setProfileNotice] = useState("");
  const [railOpen, setRailOpen] = useState(true);
  const [narrowLayout, setNarrowLayout] = useState(false);
  const [contextOpen, setContextOpen] = useState(false);
  const [profileDefaultsLoading, setProfileDefaultsLoading] = useState(false);
  const [correctionRefresh, setCorrectionRefresh] = useState(0);
  const [exploreFilters, setExploreFilters] = useState(null);
  const [openingGraphSearch, setOpeningGraphSearch] = useState(false);
  const graphSearchPending = useRef(false);
  const graphSearchTarget = useRef(null);
  const [contextChoices, setContextChoices] = useState({
    samePlace: false,
    recentYears: 0,
    version: 3, paperScope: "chosen", publicationScope: "eligible", publicationFilters: [],
    paperTitles: [], selectedPapers: [],
  });
  const [queuedFollowUp, setQueuedFollowUp] = useState("");
  const [pendingConfirm, setPendingConfirm] = useState(null);
  const [exitStage, setExitStage] = useState(null);

  const [messages, setMessages] = useState([]);
  const [inputValue, setInputValue] = useState("");
  const [phase, setPhase] = useState(PHASE.IDLE);
  const [agentStatus, setAgentStatus] = useState("");
  const [shortlistKind, setShortlistKind] = useState("");
  const [candidatesReviewed, setCandidatesReviewed] = useState(0);
  const [workingContext, setWorkingContext] = useState({ goal: "", requirements: [] });
  const [currentSessionId, setCurrentSessionId] = useState(null);
  const [sessions, setSessions] = useState([]);
  const [failedHistoryTarget, setFailedHistoryTarget] = useState(null);
  const [openingSession, setOpeningSession] = useState(false);
  const [sessionStatus, setSessionStatus] = useState({ loading: true, saving: false, error: "" });

  const [currentQuery, setCurrentQuery] = useState("");
  const [researchPlan, setResearchPlan] = useState(null);
  const [pastQueries, setPastQueries] = useState([]);
  const [priorInputs, setPriorInputs] = useState([]);
  const [candidates, setCandidates] = useState([]);
  const [rerankedMap, setRerankedMap] = useState({});
  const [rerankProgress, setRerankProgress] = useState({ done: 0, total: 0 });
  const [rerankError, setRerankError] = useState(false);
  const [expandedCards, setExpandedCards] = useState({});
  const [reportModalOpen, setReportModalOpen] = useState(false);
  const [reportFeedback, setReportFeedback] = useState("");
  const [reportPageContext, setReportPageContext] = useState("author-info");
  const [reportSubmitting, setReportSubmitting] = useState(false);
  const [reportStatus, setReportStatus] = useState("");

  const hiddenSessionIdsRef = useRef(new Set());
  const sessionHydratingRef = useRef(false);
  const sessionBootstrappedRef = useRef(false);
  const sessionSaveTimerRef = useRef(null);
  const sessionCreateRef = useRef(null);
  const sessionNavigationRef = useRef(null);
  const documentNavigationRef = useRef(null);
  const sessionWriteQueueRef = useRef(Promise.resolve());
  const sessionRevisionsRef = useRef(new Map());
  const sessionConflictsRef = useRef(new Set());
  const sessionSnapshotRef = useRef(null);
  const lastSaveMessagesRef = useRef(null);
  const currentSessionIdRef = useRef(null);
  const savedFingerprintRef = useRef("");
  const baselineSessionRef = useRef(null);
  const chatAbortRef = useRef(null);
  const searchAbortRef = useRef(null);
  const rerankAbortRef = useRef(null);
  const handleSendRef = useRef(null);
  const entryParamsRef = useRef(null);
  const composerGenerationRef = useRef(0);
  const pendingStarterRef = useRef(null);
  const editComposer = useCallback(text => {
    pendingStarterRef.current = null;
    setInputValue(text);
  }, []);
  const attachmentReadsRef = useRef(new Set());
  const cancelAttachmentReads = useCallback(() => {
    for (const controller of attachmentReadsRef.current) controller.abort();
    attachmentReadsRef.current.clear();
    setReadingAttachments(false);
  }, []);
  const resetComposer = useCallback(() => {
    pendingStarterRef.current = null;
    composerGenerationRef.current += 1;
    cancelAttachmentReads();
    setQueuedFollowUp("");
    setAttachmentNotice("");
    setAttachedPapers([]);
    setInputValue("");
  }, [cancelAttachmentReads]);
  useEffect(() => () => {
    composerGenerationRef.current += 1;
    for (const controller of attachmentReadsRef.current) controller.abort();
    attachmentReadsRef.current.clear();
  }, []);

  const linked = aid !== UNLINKED_AID;
  const inIframe = embedded;
  const focalName = authorInfo?.name || seekerName;

  useEffect(() => {
    currentSessionIdRef.current = currentSessionId;
  }, [currentSessionId]);

  const persistRail = useCallback((open) => {
    setRailOpen(open);
    try {
      const key = window.matchMedia(NARROW_LAYOUT_QUERY).matches ? MOBILE_RAIL_STORAGE_KEY : RAIL_STORAGE_KEY;
      sessionStorage.setItem(key, open ? "open" : "closed");
    } catch {
      // Session storage can be unavailable in a private frame.
    }
  }, []);

  useEffect(() => {
    const narrow = window.matchMedia(NARROW_LAYOUT_QUERY);
    const apply = () => {
      setNarrowLayout(narrow.matches);
      let stored = "";
      try {
        stored = (narrow.matches && sessionStorage.getItem(MOBILE_RAIL_STORAGE_KEY))
          || sessionStorage.getItem(RAIL_STORAGE_KEY) || "";
      } catch {
        // Use the default for this layout.
      }
      if (stored === "open" || stored === "closed") setRailOpen(stored === "open");
      else setRailOpen(!narrow.matches);
    };
    apply();
    narrow.addEventListener("change", apply);
    return () => {
      narrow.removeEventListener("change", apply);
    };
  }, []);

  const contextReferenceKey = JSON.stringify({ papers: contextChoices.selectedPapers || [], legacy: contextChoices.paperTitles || [], filters:contextChoices.publicationFilters || [] });
  useEffect(() => {
    const controller = new AbortController();
    const resolve = async () => {
      const response = await fetch(matrixApiPath('/api/context-publications/resolve'), { method: 'POST',
        headers: { 'Content-Type': 'application/json' }, signal: controller.signal,
        body: JSON.stringify({ author_id: String(aid), references: (contextChoices.selectedPapers || []).map(p => ({ author_id: String(p.author_id), work_id: p.work_id })),
          legacy_titles: contextChoices.paperTitles || [], publication_filters:contextChoices.publicationFilters || [] }) });
      if (!response.ok) return;
      const result = await response.json();
      if(controller.signal.aborted) return;
      const selected = result.selected_publications || [];
      setContextChoices(current => {
        if (JSON.stringify({papers:current.selectedPapers || [],legacy:current.paperTitles || [],filters:current.publicationFilters || []}) !== contextReferenceKey) return current;
        return JSON.stringify(current.selectedPapers || []) === JSON.stringify(selected) && !(current.paperTitles || []).length
          ? current : { ...current, version: 3, selectedPapers: selected, paperTitles: [], paperScope: 'chosen' };
      });
    };
    if ((contextChoices.selectedPapers || []).length || (contextChoices.paperTitles || []).length) resolve().catch(() => {});
    const refresh = () => resolve().catch(() => {});
    window.addEventListener('focus', refresh);
    return () => { controller.abort(); window.removeEventListener('focus', refresh); };
  }, [aid, currentSessionId, contextReferenceKey, contextOpen, correctionRefresh]);

  const resetWorkflowState = useCallback((personalContext = structuredClone(EMPTY_RESEARCH_CONTEXT)) => {
    savedFingerprintRef.current = "";
    baselineSessionRef.current = null;
    setContextPersonIds([]);
    setContextOpen(false);
    setExploreFilters(null);
    setContextChoices({ personalContext, version: 3, samePlace: false, recentYears: 0, paperScope: "chosen", paperTitles: [], selectedPapers: [], publicationScope: "eligible", publicationFilters: [] });
    resetComposer();
    setGraphHandoffPersonId(null);
    setMessages([]);
    setPhase(PHASE.IDLE);
    setCurrentQuery("");
    setWorkingContext({ goal: "", requirements: [] });
    setShortlistKind("");
    setResearchPlan(null);
    setPastQueries([]);
    setPriorInputs([]);
    setCandidates([]);
    setRerankedMap({});
    setRerankProgress({ done: 0, total: 0 });
    setExpandedCards({});
    setProfileNotice("");
    setFollowUps([]);
  }, [resetComposer]);

  const upsertSessionSummary = useCallback((session) => {
    if (!session || hiddenSessionIdsRef.current.has(session.id)) return;
    setSessions((prev) => {
      const tagged = session.intent === "mentor" || session.intent === "collaborator"
        ? session
        : { ...session, intent };
      const next = [tagged, ...prev.filter((item) => item.id !== tagged.id)];
      next.sort((a, b) => new Date(b.last_message_at).getTime() - new Date(a.last_message_at).getTime());
      return next;
    });
  }, [intent]);

  const buildSessionStateSnapshot = useCallback(
    () => ({
      phase,
      currentQuery,
      researchPlan,
      pastQueries,
      priorInputs,
      candidates,
      rerankedMap,
      rerankProgress,
      expandedCards,
      intent,
      searchIntent,
      contextPersonIds,
      graphContextPeople,
      workingContext,
      shortlistKind,
      candidatesReviewed,
      contextChoices, exploreFilters,
    }),
    [phase, currentQuery, researchPlan, pastQueries, priorInputs, candidates, rerankedMap, rerankProgress, expandedCards, intent, searchIntent, contextPersonIds, graphContextPeople, workingContext, shortlistKind, candidatesReviewed, contextChoices, exploreFilters]
  );

  sessionSnapshotRef.current = { aid, focalName, matrixUserToken, messages, state: buildSessionStateSnapshot() };

  const applySessionSnapshot = useCallback((session, revealChat) => {
    resetComposer();
    if (revealChat && window.matchMedia(NARROW_LAYOUT_QUERY).matches) setRailOpen(false);
    if (session?.id) sessionRevisionsRef.current.set(session.id, session.revision);
    setFollowUps([]); // Suggestions belong to the last live response, not another chat.
    const snapshot = session?.state || {};
    const restoredMessages = (Array.isArray(session?.messages) ? session.messages : []).map(normalizeMessage);

    sessionHydratingRef.current = true;
    baselineSessionRef.current = session?.id || null;
    currentSessionIdRef.current = session?.id || null;
    setCurrentSessionId(session?.id || null);
    const restoredContextIds = Array.isArray(snapshot.contextPersonIds)
      ? snapshot.contextPersonIds
      : [...(Array.isArray(snapshot.mentorContextIds) ? snapshot.mentorContextIds : []), ...(Array.isArray(snapshot.teamMemberIds) ? snapshot.teamMemberIds : [])];
    setContextPersonIds([...new Set(restoredContextIds.map(Number).filter(Number.isInteger))].slice(0, MAX_CONTEXT_PEOPLE));
    setGraphHandoffPersonId(null);
    setGraphContextPeople(
      (Array.isArray(snapshot.graphContextPeople) ? snapshot.graphContextPeople : [])
        .map((person) => ({
          authorId: Number(person?.authorId),
          name: String(person?.name || "").trim(),
          affiliation: String(person?.affiliation || "").trim(),
          source: person?.source === "matrix" ? "matrix" : "graph",
        }))
        .filter((person) => Number.isInteger(person.authorId) && person.name)
        .slice(0, MAX_CONTEXT_PEOPLE)
    );
    setMessages(restoredMessages);
    setPhase(Array.isArray(snapshot.candidates) && snapshot.candidates.length ? PHASE.DONE : PHASE.IDLE);
    setCurrentQuery(typeof snapshot.currentQuery === "string" ? snapshot.currentQuery : "");
    setWorkingContext(
      snapshot.workingContext && typeof snapshot.workingContext === "object"
        ? {
            goal: String(snapshot.workingContext.goal || "").slice(0, 500),
            requirements: Array.isArray(snapshot.workingContext.requirements)
              ? snapshot.workingContext.requirements.map(String).slice(0, 8)
              : [],
          }
        : { goal: "", requirements: [] }
    );
    setShortlistKind(typeof snapshot.shortlistKind === "string" ? snapshot.shortlistKind : "");
    setCandidatesReviewed(Number(snapshot.candidatesReviewed) || 0);
    setResearchPlan(snapshot.researchPlan && typeof snapshot.researchPlan === "object" ? snapshot.researchPlan : null);
    setPastQueries(Array.isArray(snapshot.pastQueries) ? snapshot.pastQueries : []);
    setPriorInputs(Array.isArray(snapshot.priorInputs) ? snapshot.priorInputs : []);
    setCandidates(Array.isArray(snapshot.candidates) ? snapshot.candidates : []);
    setRerankedMap(snapshot.rerankedMap && typeof snapshot.rerankedMap === "object" ? snapshot.rerankedMap : {});
    setRerankProgress(
      snapshot.rerankProgress && typeof snapshot.rerankProgress === "object"
        ? {
            done: Number(snapshot.rerankProgress.done) || 0,
            total: Number(snapshot.rerankProgress.total) || 0,
          }
        : { done: 0, total: 0 }
    );
    setExpandedCards(
      snapshot.expandedCards && typeof snapshot.expandedCards === "object" ? snapshot.expandedCards : {}
    );
    setExploreFilters(graphExploreFilters(snapshot.exploreFilters));
    const restoredChoices = snapshot.contextChoices && typeof snapshot.contextChoices === "object" ? snapshot.contextChoices : {};
    setContextChoices({
      personalContext: topicContext(restoredChoices.personalContext?.topics, restoredChoices.personalContext?.useInterests !== false),
      legacyPersonalContext: restoredChoices.legacyPersonalContext || (
        restoredChoices.personalContext && !Array.isArray(restoredChoices.personalContext.topics)
          ? restoredChoices.personalContext : undefined),
      samePlace: false,
      recentYears: 0,
      version: 3, paperScope: "chosen", publicationScope: restoredChoices.publicationScope || (restoredChoices.selectedPapers?.length ? "selected" : "eligible"), publicationFilters: (restoredChoices.publicationFilters || []).filter(f=>String(f.author_id)===String(session?.focal_author_id || session?.aid || aid)),
      selectedPapers: ownPublicationChoices(restoredChoices,session?.focal_author_id || session?.aid || aid).selectedPapers,
      paperTitles: restoredChoices.paperScope === "chosen" && Array.isArray(restoredChoices.paperTitles) ? restoredChoices.paperTitles.map(String) : [],
    });
    if (snapshot.searchIntent === "mentor" || snapshot.searchIntent === "collaborator") {
      setSearchIntent(snapshot.searchIntent);
    }
    setTimeout(() => {
      sessionHydratingRef.current = false;
    }, 0);
  }, [resetComposer]);

  useEffect(() => {
    let cancelled = false;

    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), STARTUP_DEADLINE_MS);
    const {signal} = controller;
    const read = task => retryStartupRead(task, signal, () => setReconnecting(true));
    const graphMounted = /^\/matrix(?:\/|$)/.test(window.location.pathname);
    let refreshIdentity = false;
    let usedGraphCookie = false;
    setReconnecting(false);
    setStartupError("");
    const initialize = async () => {
      // React can replay this effect after URL cleanup. Keep the original entry
      // parameters for this mount so the replay still receives the graph person.
      if (entryParamsRef.current === null) {
        entryParamsRef.current = new URLSearchParams(window.location.search);
      }
      const params = new URLSearchParams(entryParamsRef.current);
      const nextIntent = parsePersonaIntent(params.get("intent"));
      const graphContextId = parseAidParam(params.get("context_person_id"));
      const graphHandoff = params.get("handoff") === "person" && graphContextId !== UNLINKED_AID;
      const graphContextNumber = Number(graphContextId);
      const freshConversation = params.get('fresh') === '1' || graphHandoff;
      if (freshConversation) {
        params.delete('fresh');
      }
      if (graphHandoff) {
        params.delete("handoff");
        params.delete("context_person_id");
      }
      let aidParam = parseAidParam(params.get("aid"));
      const tokenFromUrl = params.get("mx_user_token") || "";
      let seekerNameParam = String(params.get("seeker_name") || "").trim();
      const storedToken =
        typeof window !== "undefined" ? window.sessionStorage.getItem(SESSION_TOKEN_STORAGE_KEY) || "" : "";
      const authHandoff = params.get("auth_handoff") === "1";
      params.delete("auth_handoff");
      let resolvedToken = tokenFromUrl || (authHandoff ? "" : storedToken);
      if (authHandoff && !tokenFromUrl) window.sessionStorage.removeItem(SESSION_TOKEN_STORAGE_KEY);
      const isEmbedded = params.get("embedded") === "1" || inBridgeIframe();

      if (tokenFromUrl && typeof window !== "undefined") {
        window.sessionStorage.setItem(SESSION_TOKEN_STORAGE_KEY, tokenFromUrl);
        params.delete("mx_user_token");
        const nextSearch = params.toString();
        const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
        window.history.replaceState({}, "", nextUrl);
      } else if (freshConversation || graphHandoff || authHandoff) {
        const nextSearch = params.toString();
        const nextUrl = `${window.location.pathname}${nextSearch ? `?${nextSearch}` : ""}${window.location.hash}`;
        window.history.replaceState({}, "", nextUrl);
      }

      // A handoff may be missing or expired. Recover both the token and its
      // person from the current graph cookie so accounts cannot be mixed.
      if (graphMounted && (!isEmbedded || refreshIdentity || (authHandoff && !tokenFromUrl))) {
        window.sessionStorage.removeItem(SESSION_TOKEN_STORAGE_KEY);
        usedGraphCookie = true;
        const identity = await read(() => bootstrapGraphSession({ signal }));
        if (isEmbedded && !identity.token && (resolvedToken || seekerNameParam || aidParam !== UNLINKED_AID)) {
          throw httpReadError("Graph sign-in has expired", 401);
        }
        if (cancelled) return;
        resolvedToken = identity.token;
        aidParam = parseAidParam(identity.authorId);
        seekerNameParam = identity.name;
        if (resolvedToken) window.sessionStorage.setItem(SESSION_TOKEN_STORAGE_KEY, resolvedToken);
      }

      setIntent(nextIntent);
      setSearchIntent(nextIntent);
      setAid(aidParam);
      setAuthorInfo(null);
      setSeekerName(seekerNameParam);
      setEmbedded(isEmbedded);
      setMatrixUserToken(resolvedToken);

      const readAuthor = id => read(() => fetchAuthor(id, signal)).catch(error => {
        if (error.status === 404) return null;
        throw error;
      });
      const [fetchedAuthor, fetchedGraphPerson, initialPersonalContext, historyPayload] = await Promise.all([
        aidParam !== UNLINKED_AID ? readAuthor(aidParam) : null,
        graphHandoff && Number.isInteger(graphContextNumber) ? readAuthor(graphContextId) : null,
        read(() => loadResearchContext(signal)),
        resolvedToken ? read(() => listChatSessions({ authToken: resolvedToken, signal })) : null,
      ]);
      if (cancelled) return;
      setAuthorInfo(fetchedAuthor);
      if (!graphHandoff || !fetchedGraphPerson) {
        setGraphContextPeople([]);
        setGraphHandoffPersonId(null);
      }

      const applyGraphHandoff = () => {
        if (!graphHandoff || !Number.isInteger(graphContextNumber)) return;
        if (!fetchedGraphPerson?.name) {
          setProfileNotice("The selected researcher could not be loaded. Reopen their graph profile and try again.");
          return;
        }
        // Apply identity and selection together, after any history reset/restore.
        setGraphContextPeople([{
          authorId: graphContextNumber,
          name: String(fetchedGraphPerson.name).trim(),
          affiliation: String(fetchedGraphPerson.affiliation || "").trim(),
          papers: Array.isArray(fetchedGraphPerson.papers) ? fetchedGraphPerson.papers : [],
          source: "graph",
        }]);
        setGraphHandoffPersonId(graphContextNumber);
        setContextPersonIds([graphContextNumber]);
        setInputValue("");
      };

      if (!resolvedToken) {
        if (cancelled) return;
        resetWorkflowState(initialPersonalContext);
        applyGraphHandoff();
        setSessionStatus({ loading: false, saving: false, error: "" });
        sessionBootstrappedRef.current = true;
        setUiReady(true);
        return;
      }

      if (!Array.isArray(historyPayload?.sessions)) throw new Error("Invalid chat history");
      const mergedSessions = historyPayload.sessions.sort((a, b) => new Date(b.last_message_at).getTime() - new Date(a.last_message_at).getTime());
      setSessions(mergedSessions);
      let effectiveIntent = nextIntent;
      const requestedSessionId = graphHandoff ? "" : params.get("session") || "";
      const requestedSession = requestedSessionId
        ? mergedSessions.find((item) => item.id === requestedSessionId)
        : null;
      if (requestedSession && (requestedSession.intent === "mentor" || requestedSession.intent === "collaborator")) {
        effectiveIntent = requestedSession.intent;
      }
      if (requestedSessionId) {
        params.delete("session");
        params.set("intent", effectiveIntent);
        window.history.replaceState({}, "", `${window.location.pathname}?${params.toString()}`);
      }
      setIntent(effectiveIntent);
      setSearchIntent(effectiveIntent);
      const restoreTarget = requestedSession
        || (!freshConversation ? mergedSessions.find((item) => item.intent === effectiveIntent) : null);
      if (restoreTarget) {
        const latestPayload = await read(() => getChatSession({ sessionId: restoreTarget.id, authToken: resolvedToken, signal }));
        if (cancelled) return;
        if (latestPayload?.session?.id !== restoreTarget.id) throw new Error("Invalid saved chat");
        applySessionSnapshot(latestPayload.session, Boolean(requestedSession));
      } else {
        resetWorkflowState(initialPersonalContext);
      }
      applyGraphHandoff();
      setSessionStatus({ loading: false, saving: false, error: "" });
      if (!cancelled) {
        sessionBootstrappedRef.current = true;
        setUiReady(true);
      }
    };

    initialize().catch(error => {
      if (error.status !== 401 || !graphMounted || usedGraphCookie || signal.aborted) throw error;
      refreshIdentity = true;
      return initialize();
    }).catch(error => {
      if (cancelled) return;
      setStartupError(error.status === 401 || error.status === 403
        ? "Your sign-in could not be verified. Return to the graph to sign in again, then reopen chat."
        : "We couldn't load your chat and research context. Please retry.");
    }).finally(() => { window.clearTimeout(timeout); controller.abort(); });

    return () => {
      cancelled = true;
      controller.abort();
      window.clearTimeout(timeout);
      if (sessionSaveTimerRef.current) window.clearTimeout(sessionSaveTimerRef.current);
    };
  }, [applySessionSnapshot, resetWorkflowState, startupAttempt]);

  useEffect(() => {
    if (!inIframe) return undefined;
    const onMessage = (event) => {
      if (event.source !== window.parent || !isBridgeOrigin(event.origin)) return;
      const data = event.data;
      if (!data || typeof data !== "object") return;
      if (data.type === BRIDGE_MSG.RESEARCH_INTERESTS && data.applyToConversation === true && Array.isArray(data.topics)) {
        setContextChoices(current => ({...current,personalContext:topicContext(data.topics)}));
        return;
      }
      if (data.type === BRIDGE_MSG.SAVED_PEOPLE && Array.isArray(data.people)) {
        setSavedPeople(data.people);
        setSavedPeopleReady(true);
        setSavedSyncNotice(['error', 'pending', 'syncing'].includes(data.syncStatus?.state)
          ? data.syncStatus.message : '');
      }
      if (data.type === BRIDGE_MSG.PROFILE_UPDATED) {
        window.dispatchEvent(new Event("focus"));
        setContextOpen(false);
        setCorrectionRefresh(value => value + 1);
      }
      if (data.type === BRIDGE_MSG.OPEN_PERSON_RESULT) {
        if (!data.ok) {
          setProfileNotice("That researcher is not on the loaded map.");
        }
      }
    };
    window.addEventListener("message", onMessage);
    postToBridge({ type: BRIDGE_MSG.REQUEST_SAVED, supportsSaveBeforeClose: true });
    return () => window.removeEventListener("message", onMessage);
  }, [inIframe]);

  useEffect(() => {
    if (!uiReady || inIframe) return undefined;
    let cancelled = false;
    accountSavedPeople().then(data => {
      if (!cancelled) { setSavedPeople(data.people || []); setSavedPeopleReady(true); }
    }).catch(() => { /* Anonymous visitors can still chat; saves explain the sign-in requirement. */ });
    return () => { cancelled = true; };
  }, [uiReady, inIframe]);

  useEffect(() => {
    if (!profileNotice) return undefined;
    const timer = window.setTimeout(() => setProfileNotice(""), 4200);
    return () => window.clearTimeout(timer);
  }, [profileNotice]);

  useEffect(() => {
    if (!savedPeopleReady) return;
    const availableIds = new Set(savedPeople.map((person) => Number(person.authorId)));
    graphContextPeople.forEach((person) => availableIds.add(Number(person.authorId)));
    setContextPersonIds((current) => current.filter((authorId) => availableIds.has(Number(authorId))));
  }, [graphContextPeople, savedPeople, savedPeopleReady]);

  useEffect(() => {
    document.title = focalName ? `Ask TalentKG | Research guide for ${focalName}` : "Ask TalentKG | Research guide";
  }, [focalName]);

  const contextPeople = useMemo(() => {
    const byId = new Map();
    savedPeople.forEach((person) => byId.set(Number(person.authorId), person));
    graphContextPeople.forEach((person) => byId.set(Number(person.authorId), person));
    return contextPersonIds
      .map((authorId) => byId.get(Number(authorId)))
      .filter(Boolean);
  }, [contextPersonIds, graphContextPeople, savedPeople]);

  const [shortlistCheck, setShortlistCheck] = useState(null);
  const [shortlistAttempt, setShortlistAttempt] = useState(0);
  const validationKey = JSON.stringify([currentSessionId, correctionRefresh, shortlistAttempt, shortlistReferences(candidates)]);
  const shortlistStatus = shortlistCheck?.key === validationKey ? shortlistCheck.status : "checking";
  useEffect(() => {
    if (!candidates.length) return;
    const controller = new AbortController();
    Promise.all(candidates.map(person => validateShortlistCandidate(person, controller.signal))).then(rows => {
      if (controller.signal.aborted) return;
      const valid = rows.filter(Boolean);
      setCandidates(valid);
      const changed = new Set(candidates.filter((person, i) =>
        !rows[i] || rows[i].papers.length !== (person.papers || []).length
      ).map(person => String(person.author_id)));
      if (changed.size) {
        setRerankedMap(current => Object.fromEntries(Object.entries(current).map(([id, value]) =>
          [id, changed.has(id) ? { ...value, explanation: "", justification: "" } : value]
        )));
      }
      setShortlistCheck({ key: validationKey, status: "ready" });
    }).catch(() => {
      if (!controller.signal.aborted) setShortlistCheck({ key: validationKey, status: "failed" });
    });
    return () => controller.abort();
  }, [validationKey]);

  const addMessage = useCallback((role, content, extra = {}) => {
    setMessages((prev) => [
      ...prev,
      normalizeMessage({ role, content, at: Date.now(), ...extra }, prev.length),
    ]);
  }, []);

  const ensureCurrentSession = useCallback(async (initialMessages) => {
    const snapshot = sessionSnapshotRef.current;
    if (!snapshot.matrixUserToken) return null;
    if (currentSessionIdRef.current) return currentSessionIdRef.current;
    if (!sessionCreateRef.current) {
      const initial = initialMessages || snapshot.messages;
      sessionCreateRef.current = createChatSession({
        aid: snapshot.aid,
        focalAuthorName: snapshot.focalName || "",
        messages: initial,
        state: snapshot.state,
        authToken: snapshot.matrixUserToken,
      }).then(({ session }) => {
        sessionRevisionsRef.current.set(session.id, session.revision);
        savedFingerprintRef.current = sessionFingerprint(initial, snapshot.state);
        currentSessionIdRef.current = session.id;
        setCurrentSessionId(session.id);
        upsertSessionSummary(session);
        return session.id;
      }).finally(() => { sessionCreateRef.current = null; });
    }
    return sessionCreateRef.current;
  }, [upsertSessionSummary]);

  const persistSessionNow = useCallback(() => {
    const snapshot = sessionSnapshotRef.current;
    if (!snapshot.matrixUserToken || !hasUserMessage(snapshot.messages)) return Promise.resolve(currentSessionIdRef.current);
    const targetId = currentSessionIdRef.current;
    const fingerprint = sessionFingerprint(snapshot.messages, snapshot.state);
    const write = async () => {
      if (hiddenSessionIdsRef.current.has(targetId)) return targetId;
      if (sessionConflictsRef.current.has(targetId)) {
        const error = new Error("This chat changed in another tab or device. Save a separate copy to keep your conversation.");
        error.status = 409;
        throw error;
      }
      if (targetId === currentSessionIdRef.current && targetId && fingerprint === savedFingerprintRef.current) return targetId;
      setSessionStatus((prev) => ({ ...prev, saving: true, error: "" }));
      const sessionId = targetId || await ensureCurrentSession(snapshot.messages);
      if (hiddenSessionIdsRef.current.has(sessionId)) return sessionId;
      const { session } = await saveChatSession({
        sessionId,
        expectedRevision: sessionRevisionsRef.current.get(sessionId),
        aid: snapshot.aid,
        focalAuthorName: snapshot.focalName || "",
        messages: snapshot.messages,
        state: snapshot.state,
        authToken: snapshot.matrixUserToken,
      });
      sessionRevisionsRef.current.set(sessionId, session.revision);
      if (currentSessionIdRef.current === sessionId) savedFingerprintRef.current = fingerprint;
      upsertSessionSummary(session);
      setSessionStatus((prev) => ({ ...prev, saving: false, error: "" }));
      return sessionId;
    };
    // Lifecycle flushes also join the queue: two writes must not use the same revision.
    const pending = sessionWriteQueueRef.current.catch(() => {}).then(write).catch((error) => {
      console.error("Failed to persist chat session:", error);
      if (error.status === 409) {
        sessionConflictsRef.current.add(targetId || currentSessionIdRef.current);
        setRailOpen(true);
      }
      setSessionStatus((prev) => ({ ...prev, saving: false, conflict: error.status === 409,
        error: error.status === 409 ? error.message : "Could not save this chat." }));
      throw error;
    });
    sessionWriteQueueRef.current = pending;
    return pending;
  }, [ensureCurrentSession, upsertSessionSummary]);

  const retrySession = useCallback(async () => {
    try {
      setSessionStatus((prev) => ({ ...prev, loading: true, error: "" }));
      if (sessionConflictsRef.current.has(currentSessionIdRef.current)) {
        // Explicit user action keeps both versions; never retry a conflicting write.
        await sessionWriteQueueRef.current.catch(() => {});
        const snapshot = sessionSnapshotRef.current;
        const {session} = await createChatSession({aid:snapshot.aid, focalAuthorName:snapshot.focalName,
          messages:snapshot.messages, state:snapshot.state, authToken:snapshot.matrixUserToken});
        sessionRevisionsRef.current.set(session.id, session.revision);
        savedFingerprintRef.current = sessionFingerprint(snapshot.messages, snapshot.state);
        currentSessionIdRef.current = session.id;
        setCurrentSessionId(session.id);
        upsertSessionSummary(session);
      } else {
        await persistSessionNow();
      }
      const payload = await listChatSessions({ authToken: matrixUserToken });
      setSessions(Array.isArray(payload.sessions) ? payload.sessions : []);
      setSessionStatus({ loading: false, saving: false, error: "" });
    } catch {
      setSessionStatus({ loading: false, saving: false, error: "Could not save or load chats. Try again." });
    }
  }, [matrixUserToken, persistSessionNow, upsertSessionSummary]);

  const handleStop = useCallback(() => {
    chatAbortRef.current?.abort();
    searchAbortRef.current?.abort();
    rerankAbortRef.current?.abort();
    chatAbortRef.current = null;
    searchAbortRef.current = null;
    rerankAbortRef.current = null;
    setPhase(candidates.length > 0 ? PHASE.DONE : PHASE.IDLE);
    addMessage("assistant", "Stopped.", { stopped: true });
  }, [addMessage, candidates.length]);

  useEffect(() => () => sessionNavigationRef.current?.abort(), []);

  const cancelSessionNavigation = useCallback(() => {
    if (!sessionNavigationRef.current) return;
    if (documentNavigationRef.current === sessionNavigationRef.current) {
      window.stop();
      documentNavigationRef.current = null;
    }
    sessionNavigationRef.current.abort();
    sessionNavigationRef.current = null;
    setOpeningSession(false);
    setProfileDefaultsLoading(false);
    setSessionStatus(prev => ({ ...prev, loading: false }));
  }, []);

  // A cross-intent navigation owns the old composer until its document is left.
  // Browser Back can restore that document from the back-forward cache.
  useEffect(() => {
    const restore = event => {
      if (!event.persisted) return;
      documentNavigationRef.current = null;
      cancelSessionNavigation();
    };
    window.addEventListener("pageshow", restore);
    return () => window.removeEventListener("pageshow", restore);
  }, [cancelSessionNavigation]);

  const beginSessionNavigation = useCallback(() => {
    cancelSessionNavigation();
    const controller = new AbortController();
    sessionNavigationRef.current = controller;
    setOpeningSession(true);
    setContextOpen(false);
    return controller;
  }, [cancelSessionNavigation]);

  const finishSessionNavigation = useCallback((controller) => {
    if (!controller || sessionNavigationRef.current !== controller) return;
    sessionNavigationRef.current = null;
    setOpeningSession(false);
  }, []);

  const startNewSession = useCallback(async (signal) => {
    setProfileDefaultsLoading(true);
    try {
      const personalContext = await loadResearchContext(signal);
      if (signal.aborted) return;
      savedFingerprintRef.current = "";
      baselineSessionRef.current = null;
      currentSessionIdRef.current = null;
      setCurrentSessionId(null);
      resetWorkflowState(personalContext);
    } catch {
      if (!signal.aborted) setProfileNotice('Could not load your profile. New chat was not opened; please retry.');
    } finally {
      if (!signal.aborted) setProfileDefaultsLoading(false);
    }
  }, [resetWorkflowState]);

  const navigateToSession = useCallback((targetIntent, sessionId) => {
    const params = new URLSearchParams(window.location.search);
    params.set("intent", targetIntent);
    params.delete("fresh");
    if (sessionId) params.set("session", sessionId);
    else params.delete("session");
    // A fresh document prevents old requests, save callbacks and selected context leaking across modes.
    window.location.assign(`${window.location.pathname}?${params.toString()}`);
  }, []);

  const changeSession = useCallback(async (target) => {
    const controller = beginSessionNavigation();
    const { signal } = controller;
    try {
      try { await persistSessionNow(); } catch { return; }
      if (signal.aborted) return;
      if (target.type === "new") {
        await startNewSession(signal);
      } else if (target.sessionIntent && target.sessionIntent !== intent) {
        navigateToSession(target.sessionIntent, target.sessionId);
        documentNavigationRef.current = controller;
      } else {
        setSessionStatus(prev => ({ ...prev, loading: true, error: "" }));
        const payload = await getChatSession({ sessionId: target.sessionId, authToken: matrixUserToken, signal });
        if (signal.aborted) return;
        applySessionSnapshot(payload.session, true);
        setSessionStatus(prev => ({ ...prev, loading: false }));
      }
    } catch (error) {
      if (signal.aborted) return;
      console.error("Failed to load chat session:", error);
      setFailedHistoryTarget(target);
      setSessionStatus(prev => ({ ...prev, loading: false }));
      setRailOpen(true);
    } finally {
      if (documentNavigationRef.current !== controller) finishSessionNavigation(controller);
    }
  }, [applySessionSnapshot, beginSessionNavigation, finishSessionNavigation, intent, matrixUserToken, navigateToSession, persistSessionNow, startNewSession]);

  const requestSessionChange = useCallback((target) => {
    setFailedHistoryTarget(null);
    if (target.type === "switch" && target.sessionId === currentSessionIdRef.current) {
      cancelSessionNavigation();
      setPendingConfirm(null);
      return;
    }
    if (phase === PHASE.GENERATING || phase === PHASE.SEARCHING || phase === PHASE.RERANKING) {
      cancelSessionNavigation();
      setPendingConfirm(target);
      return;
    }
    return changeSession(target);
  }, [cancelSessionNavigation, changeSession, phase]);

  const handleSelectSession = (sessionId) => {
    if (!matrixUserToken || !sessionId) return;
    const selected = sessions.find(item => item.id === sessionId);
    const sessionIntent = selected?.intent === "mentor" || selected?.intent === "collaborator" ? selected.intent : null;
    return requestSessionChange({ type: "switch", sessionId, sessionIntent });
  };

  const requestRemoveSession = useCallback((sessionId) => {
    if (matrixUserToken && sessionId) setPendingConfirm({type:'remove',sessionId});
  }, [matrixUserToken]);

  const handleRemoveSession = useCallback(async (sessionId) => {
    if (!matrixUserToken) return;
    hiddenSessionIdsRef.current.add(sessionId);
    const active = sessionId === currentSessionIdRef.current;
    const snapshot = sessionSnapshotRef.current;
    const navigation = active ? beginSessionNavigation() : null;
    if (active) {
      if (sessionSaveTimerRef.current) window.clearTimeout(sessionSaveTimerRef.current);
      handleStop();
    }
    setSessionStatus(prev => ({ ...prev, loading: true, error: "" }));
    try {
      await sessionWriteQueueRef.current.catch(() => {});
      if (active && hasUserMessage(snapshot.messages)) {
        await saveChatSession({sessionId,aid:snapshot.aid,focalAuthorName:snapshot.focalName || "",
          messages:snapshot.messages,state:snapshot.state,authToken:matrixUserToken,expectedRevision:sessionRevisionsRef.current.get(sessionId)});
      }
      await removeChatSession({ sessionId, authToken: matrixUserToken });
      setSessions(prev => prev.filter(session => session.id !== sessionId));
      setFailedHistoryTarget(current => current?.sessionId === sessionId ? null : current);
      if (navigation?.signal.aborted) return;
      if (active) await startNewSession(navigation.signal);
      if (navigation?.signal.aborted) return;
      setSessionStatus(prev => ({ ...prev, loading: false, saving: false }));
    } catch (error) {
      hiddenSessionIdsRef.current.delete(sessionId);
      if (navigation?.signal.aborted) return;
      setSessionStatus(prev => ({ ...prev, loading: false, saving: false, error: error.message }));
    } finally {
      finishSessionNavigation(navigation);
    }
  }, [beginSessionNavigation, finishSessionNavigation, matrixUserToken, handleStop, startNewSession]);

  const confirmPending = useCallback(async () => {
    const pending = pendingConfirm;
    setPendingConfirm(null);
    if (!pending) return;
    if (pending.type === 'remove') {await handleRemoveSession(pending.sessionId);return;}
    handleStop();
    await changeSession(pending);
  }, [changeSession, handleRemoveSession, handleStop, pendingConfirm]);

  useEffect(() => {
    if (!sessionBootstrappedRef.current) return;
    if (!matrixUserToken) return;
    const state = buildSessionStateSnapshot();
    const fingerprint = sessionFingerprint(messages, state);
    if (baselineSessionRef.current === currentSessionId) {
      savedFingerprintRef.current = fingerprint;
      baselineSessionRef.current = null;
      sessionHydratingRef.current = false;
      return;
    }
    if (sessionHydratingRef.current || !hasUserMessage(messages) || fingerprint === savedFingerprintRef.current) return;

    if (sessionSaveTimerRef.current) window.clearTimeout(sessionSaveTimerRef.current);
    const messagesChanged = lastSaveMessagesRef.current !== messages;
    lastSaveMessagesRef.current = messages;
    sessionSaveTimerRef.current = window.setTimeout(() => {
      void persistSessionNow().catch(() => {});
    }, messagesChanged ? 0 : 600);

    return () => {
      if (sessionSaveTimerRef.current) window.clearTimeout(sessionSaveTimerRef.current);
    };
  }, [
    aid,
    focalName,
    buildSessionStateSnapshot,
    currentSessionId,
    matrixUserToken,
    messages,
    persistSessionNow,
  ]);

  useEffect(() => {
    const flush = () => {
      if (!matrixUserToken || !currentSessionIdRef.current) return;
      // Queue a keepalive save without overtaking an in-flight revision.
      void persistSessionNow().catch(() => {});
    };
    const onVisibility = () => { if (document.visibilityState === "hidden") flush(); };
    window.addEventListener("pagehide", flush);
    document.addEventListener("visibilitychange", onVisibility);
    return () => {
      window.removeEventListener("pagehide", flush);
      document.removeEventListener("visibilitychange", onVisibility);
    };
  }, [matrixUserToken, persistSessionNow, upsertSessionSummary]);

  const shortlistForChat = useCallback((activeIntent = intent) => {
    if (shortlistStatus !== "ready") return [];
    return candidates.slice(0, AGENT_RESULT_LIMIT).map((candidate) => {
      const ranked = rerankedMap[candidate.author_id] || {};
      return {
        author_id: candidate.author_id,
        name: candidate.name,
        affiliation: candidate.affiliation,
        justification: ranked.justification || "",
        hops: ranked.hops,
        mutual_coauthors: ranked.mutual_coauthors || [],
        papers: candidate.papers || [],
        intent: activeIntent,
      };
    });
  }, [candidates, intent, rerankedMap, shortlistStatus]);

  const runRerank = useCallback(
    async (cands, activeIntent = intent, queryOverride = "") => {
      const rerankController = new AbortController();
      rerankAbortRef.current = rerankController;
      setRerankProgress({ done: 0, total: 1 });
      setRerankError(false);
      try {
        const payload = await explainCandidates({
          aid: activeIntent === 'collaborator' && linked ? aid : UNLINKED_AID,
          teamMemberIds: activeIntent === 'collaborator' ? contextPersonIds.map(String) : [],
          teamPeople: activeIntent === 'collaborator'
            ? contextPeople.map((person) => {
                const fromResults = cands.find((candidate) => Number(candidate.author_id) === Number(person.authorId));
                return {
                  author_id: String(person.authorId),
                  name: person.name,
                  papers: fromResults?.papers || person.papers || [],
                };
              })
            : [],
          seekerPapers: [],
          query: queryOverride || researchPlan?.question || currentQuery,
          intent: activeIntent,
          candidates: cands,
          signal: rerankController.signal,
        });
        if (rerankController.signal.aborted) return;
        const finalResults = Array.isArray(payload.results) ? payload.results : [];
        setRerankedMap((prev) => {
          const next = { ...prev };
          for (const result of finalResults) next[result.author_id] = { ...result, justification: result.explanation, context_basis: payload.context_basis, team_count: payload.team_count };
          return next;
        });
        const expanded = {};
        [...finalResults]
          .sort((left, right) => (left.order || 99) - (right.order || 99))
          .slice(0, 3)
          .forEach((result) => {
            expanded[result.author_id] = true;
          });
        setExpandedCards(expanded);
        setRerankProgress({ done: 1, total: 1 });
        setRerankError(false);
        setPhase(PHASE.DONE);
      } catch (error) {
        if (rerankController.signal.aborted) return;
        if (error?.name !== "AbortError") {
          setRerankError(true);
        }
        setPhase(PHASE.DONE);
      } finally {
        if (rerankAbortRef.current === rerankController) rerankAbortRef.current = null;
      }
    },
    [currentQuery, researchPlan, intent, aid, linked, contextPeople, contextPersonIds]
  );

  const handleRetryNotes = useCallback(() => {
    if (!candidates.length || phase === PHASE.RERANKING || phase === PHASE.SEARCHING) return;
    setPhase(PHASE.RERANKING);
    runRerank(candidates, searchIntent);
  }, [candidates, phase, runRerank, searchIntent]);

  const clearSearchContext = useCallback(() => {
    if (!contextPersonIds.length) return;
    setContextPersonIds([]);
    setProfileNotice("People removed from this search plan.");
  }, [contextPersonIds.length]);

  const runSearch = useCallback(async (activeIntent = intent) => {
    const searchController = new AbortController();
    try {
      searchAbortRef.current = searchController;
      setSearchIntent(activeIntent);
      setRerankError(false);
      const { candidates: cands } = await searchCandidates({
        aid: linked ? aid : UNLINKED_AID,
        query: currentQuery,
        topK: RESULT_LIMIT,
        bridge2aiOnly: activeIntent === "mentor",
        outsideNetwork: activeIntent === "collaborator",
        teamMemberIds: activeIntent === "collaborator" ? contextPersonIds : [],
        researchPlan,
        authToken: matrixUserToken,
        signal: searchController.signal,
      });
      if (searchController.signal.aborted) return;
      searchAbortRef.current = null;
      const nextCandidates = Array.isArray(cands) ? cands.slice(0, RESULT_LIMIT) : [];
      setCandidates(nextCandidates);
      const expanded = {};
      nextCandidates.slice(0, 3).forEach((candidate) => {
        expanded[candidate.author_id] = true;
      });
      setExpandedCards(expanded);
      if (nextCandidates.length === 0) {
        addMessage("assistant", "No researchers found for that topic.");
        setPhase(PHASE.IDLE);
        return;
      }
      const teamContext =
        activeIntent === "collaborator" && contextPersonIds.length > 0
          ? ` Using ${contextPersonIds.length} selected ${contextPersonIds.length === 1 ? "person" : "people"} as context.`
          : "";
      addMessage(
        "assistant",
        `Researchers for "${currentQuery}".${teamContext}`
      );
      setPhase(PHASE.RERANKING);
      runRerank(nextCandidates, activeIntent);
    } catch (error) {
      if (searchController.signal.aborted) return;
      searchAbortRef.current = null;
      if (error?.name === "AbortError") {
        setPhase(candidates.length > 0 ? PHASE.DONE : PHASE.IDLE);
        return;
      }
      addMessage("assistant", `Search error: ${error.message}`);
      setPhase(PHASE.IDLE);
    }
  }, [
    addMessage,
    aid,
    candidates.length,
    currentQuery,
    researchPlan,
    intent,
    linked,
    runRerank,
    contextPersonIds,
    matrixUserToken,
  ]);

  const handleConfirmSearchPlan = useCallback(() => {
    if (!currentQuery || phase !== PHASE.AWAITING_CONFIRM) return;
    if (readingAttachments || attachmentReadsRef.current.size) return;
    if (attachedPapers.length) {
      void handleSendRef.current?.("Search this plan using the attached context.");
      return;
    }
    addMessage("user", "Search this plan.");
    addMessage("assistant", "Searching now.");
    setPhase(PHASE.SEARCHING);
    void runSearch(intent);
  }, [addMessage, attachedPapers.length, currentQuery, intent, phase, readingAttachments, runSearch]);

  const handleSend = async (presetText, requestedIntent) => {
    if (sessionNavigationRef.current) return;
    if (profileDefaultsLoading || phase === PHASE.GENERATING || chatAbortRef.current) return;
    const text = String(presetText ?? inputValue).trim();
    if (!text || readingAttachments || attachmentReadsRef.current.size) return;
    pendingStarterRef.current = null;
    let activeIntent = requestedIntent || inferPersonaIntent(text, intent);
    if (activeIntent !== intent) {
      setIntent(activeIntent);
    }
    if (phase === PHASE.SEARCHING || phase === PHASE.RERANKING) {
      setQueuedFollowUp(text);
      setInputValue("");
      return;
    }
    setInputValue("");
    setAttachmentNotice("");
    addMessage("user", text);
    setPriorInputs((prev) => [...prev.slice(-199), text]);

    const previousPhase = phase;
    setFollowUps([]);
    setPhase(PHASE.GENERATING);
    const chatController = new AbortController();
    chatAbortRef.current = chatController;
    const submittedAttachmentIds = new Set(attachedPapers.map(paper => paper.id));

    try {
      await ensureCurrentSession([...messages, normalizeMessage({ role: "user", content: text, at: Date.now() }, messages.length)]);
    } catch (sessionError) {
      if (chatController.signal.aborted) return;
      console.error("Failed to create chat session:", sessionError);
      setSessionStatus((prev) => ({
        ...prev,
        error: "Could not save this chat. Try again.",
      }));
    }
    if (chatController.signal.aborted) return;

    try {
      const result = await chatMessage({
        attachedContext: attachedPapers.map((paper) => paper.context),
        contextPersonIds,
        aid: linked ? aid : UNLINKED_AID,
        userInput: text,
        conversationHistory: [...messages, { role: "user", content: text }],
        currentQuery: currentQuery || null,
        pastQueries,
        priorInputs: [...priorInputs, text],
        searchResults: shortlistForChat(activeIntent),
        searchPhase: previousPhase,
        intent: activeIntent,
        contextChoices: contextChoicesForRequest(contextChoices, aid),
        workingContext,
        exploreFilters,
        chatSessionId: currentSessionIdRef.current,
        authToken: matrixUserToken,
        pendingResearchPlan: researchPlan?.status === "needs_clarification" ? researchPlan : null,
        onStatus: (label) => {
          if (!chatController.signal.aborted) setAgentStatus(label);
        },
        signal: chatController.signal,
      });
      if (chatController.signal.aborted) return;
      chatAbortRef.current = null;
      if (result.intent === "mentor" || result.intent === "collaborator") {
        activeIntent = result.intent;
        setIntent(activeIntent);
      }
      if (result.research_plan && typeof result.research_plan === "object") {
        setResearchPlan(result.research_plan);
      }

      if (!result.recovered) {
        setAttachedPapers(current => current.filter(paper => !submittedAttachmentIds.has(paper.id)));
      }
      if (result.action === "agent") {
        if (result.explore_filters) setExploreFilters(graphExploreFilters(result.explore_filters));
        else if (result.result_update !== "keep") setExploreFilters(null);
        setAgentStatus("");
        const newResults = Array.isArray(result.shortlist) && result.shortlist.length > 0
          && result.result_update !== "keep" && result.result_update !== "clear";
        if (result.reply || newResults) {
          addMessage("assistant", result.reply || "", { citations: result.citations, hasResults: newResults });
        }
        setFollowUps(Array.isArray(result.suggested_followups)
          ? result.suggested_followups.map(String).filter(Boolean).slice(0, 3)
          : []);
        if (result.working_context && typeof result.working_context === "object") {
          setWorkingContext({
            goal: String(result.working_context.goal || "").slice(0, 500),
            requirements: Array.isArray(result.working_context.requirements)
              ? result.working_context.requirements.map(String).slice(0, 8)
              : [],
          });
        }
        const shortlist = Array.isArray(result.shortlist) ? result.shortlist.slice(0, AGENT_RESULT_LIMIT) : [];
        const resultUpdate = ["keep", "replace", "clear"].includes(result.result_update)
          ? result.result_update
          : shortlist.length > 0 ? "replace" : "keep";
        if (resultUpdate === "clear" || (resultUpdate === "replace" && shortlist.length === 0)) {
          setCandidates([]);
          setRerankedMap({});
          setRerankProgress({ done: 0, total: 0 });
          setExpandedCards({});
          setShortlistKind("");
          if (resultUpdate === "clear") setCurrentQuery("");
        }
        if (resultUpdate === "replace" && shortlist.length > 0) {
          const title = String(result.shortlist_title || text);
          const kind = result.shortlist_kind;
          setShortlistKind(kind || "");
          setCandidatesReviewed(Number(result.candidates_reviewed) || 0);
          setSearchIntent(kind === "mentors" ? "mentor" : "collaborator");
          setCurrentQuery(title);
          setPastQueries((prev) => [...prev, title]);
          setCandidates(shortlist.map((person) => ({
            author_id: String(person.author_id),
            name: person.name,
            affiliation: person.affiliation || "",
            is_bridge2ai_member: Boolean(person.is_bridge2ai_member),
            role: String(person.role || ""),
            latest_year: String(person.latest_year || ""),
            connection: person.connection && Number.isInteger(person.connection.hops) ? person.connection : null,
            mutual_coauthors: [],
            papers: Array.isArray(person.papers) ? person.papers.slice(0, 3) : [],
          })));
          setRerankedMap(Object.fromEntries(shortlist.map((person) => [String(person.author_id), {
            explanation: person.why,
            justification: person.why,
            evidence_paper_index: 0,
            source: "agent",
          }])));
          setRerankProgress({ done: 1, total: 1 });
          setRerankError(false);
          setExpandedCards(Object.fromEntries(shortlist.slice(0, 3).map((c) => [String(c.author_id), true])));
          setPhase(PHASE.DONE);
        } else if (resultUpdate !== "keep" || candidates.length === 0) {
          setPhase(previousPhase === PHASE.GENERATING ? PHASE.IDLE : previousPhase);
        } else {
          setPhase(PHASE.DONE);
        }
      } else if (result.action === "confirm" && currentQuery) {
        addMessage("assistant", "Searching now.");
        setPhase(PHASE.SEARCHING);
        await runSearch(activeIntent);
      } else if (result.action === "search") {
        setExploreFilters(null);
        const query = result.query;
        const justification = result.justification || "";
        setShortlistKind("");
        setSearchIntent(activeIntent);
        setCurrentQuery(query);
        setPastQueries((prev) => [...prev, query]);
        if (previousPhase === PHASE.DONE || previousPhase === PHASE.IDLE) {
          setCandidates([]);
          setRerankedMap({});
          setRerankProgress({ done: 0, total: 0 });
          setExpandedCards({});
        }
        let msg = `Search for "${query}"?`;
        if (justification) msg += ` ${justification.replace(/\s+/g, " ").trim()}`;
        addMessage("assistant", msg);
        setPhase(PHASE.AWAITING_CONFIRM);
      } else if (result.action === "clarify") {
        const reply = result.reply || "What detail matters most for this search?";
        addMessage("assistant", reply);
        setPhase(PHASE.IDLE);
      } else {
        const reply = result.reply || "Ask about someone in the list, or describe a new topic.";
        addMessage("assistant", reply);
        setPhase(previousPhase === PHASE.GENERATING ? PHASE.IDLE : previousPhase);
      }
    } catch (error) {
      if (chatController.signal.aborted) return;
      setAgentStatus("");
      chatAbortRef.current = null;
      if (error?.name === "AbortError") {
        setPhase(previousPhase === PHASE.GENERATING ? PHASE.IDLE : previousPhase);
        return;
      }
      addMessage("assistant", error.message || "Chat is unavailable. Try again.");
      setPhase(previousPhase === PHASE.GENERATING ? PHASE.IDLE : previousPhase);
    }
  };

  handleSendRef.current = handleSend;

  useEffect(() => {
    if (exitStage || !queuedFollowUp || readingAttachments || attachmentReadsRef.current.size) return;
    if (phase === PHASE.GENERATING || phase === PHASE.SEARCHING || phase === PHASE.RERANKING) return;
    const text = queuedFollowUp;
    setQueuedFollowUp("");
    void handleSendRef.current?.(text);
  }, [phase, queuedFollowUp, readingAttachments, exitStage]);

  const isLoading = profileDefaultsLoading || phase === PHASE.GENERATING || phase === PHASE.SEARCHING || phase === PHASE.RERANKING;
  const canStop = isLoading && !profileDefaultsLoading;

  const savedIds = useMemo(
    () => new Set(savedPeople.map((person) => Number(person.authorId))),
    [savedPeople]
  );

  const removeContextPerson = useCallback((authorId) => {
    setContextPersonIds(current => current.filter(id => id !== authorId));
    setGraphContextPeople(current => current.filter(person => person.authorId !== authorId));
  }, []);

  const addContextPerson = useCallback((person) => {
    const authorId = Number(person?.authorId ?? person?.author_id);
    const name = String(person?.name || "").trim();
    if (!Number.isInteger(authorId) || !name || contextPersonIds.includes(authorId)) return;
    if (contextPersonIds.length >= MAX_CONTEXT_PEOPLE) return;

    setGraphContextPeople(current => [
      ...current.filter(item => contextPersonIds.includes(item.authorId)),
      { authorId, name, affiliation: String(person?.affiliation || "").trim(), source: "matrix" },
    ]);
    setContextPersonIds([...contextPersonIds, authorId]);
  }, [contextPersonIds]);

  const starterOptions = {aid, linked, choices:contextChoices, people:contextPeople, personIds:contextPersonIds};
  const starterSuggestions = useStarterSuggestions(
    contextStarters({...starterOptions, profileName: authorInfo?.name || ""}),
    starterInput(starterOptions), matrixUserToken,
    uiReady && !openingSession && !contextOpen && !isLoading && !messages.length && !candidates.length && phase === PHASE.IDLE
  );
  const starters = starterSuggestions.cards;
  const suggestionContextKey = JSON.stringify({ aid, choices: contextChoices, people: contextPersonIds });
  const {workflows, inputKey} = starterSuggestions;

  const handleUseStarter = (starter) => {
    setIntent(starter.intent === "mentor" ? "mentor" : "collaborator");
    // Keep the example editable while its personalized replacement is in flight.
    pendingStarterRef.current = matrixUserToken && !workflows
      ? {key:starter.workflowKey, example:starter.prompt, inputKey, contextKey:suggestionContextKey, token:matrixUserToken}
      : null;
    setInputValue(starter.prompt);
  };

  useEffect(() => {
    const pending = pendingStarterRef.current;
    if (!pending) return;
    if (pending.inputKey !== inputKey || pending.contextKey !== suggestionContextKey || pending.token !== matrixUserToken || openingSession) {
      pendingStarterRef.current = null;
      return;
    }
    const personalized = workflows?.[pending.key]?.question;
    if (personalized) {
      pendingStarterRef.current = null;
      setInputValue(text => text === pending.example ? personalized : text);
    }
  }, [workflows, inputKey, suggestionContextKey, matrixUserToken, openingSession]);

  useEffect(() => { setFollowUps([]); }, [suggestionContextKey]);

  const suggestedPrompts = conversationFollowUps({
    suggestions: followUps, messages, starters,
    busy: isLoading || phase === PHASE.AWAITING_CONFIRM,
  });

  const graphHandoffPerson = contextPeople.find(
    (person) => Number(person.authorId) === graphHandoffPersonId
  );
  const graphHandoffDraftPrompts = graphHandoffPerson
    ? [
        "What evidence supports this person’s fit for my topic?",
        "What complementary expertise would a team around them need?",
      ]
    : [];

  const handleAttachFiles = useCallback(async (fileList) => {
    const generation = composerGenerationRef.current;
    const controller = new AbortController();
    attachmentReadsRef.current.add(controller);
    setReadingAttachments(true);
    setAttachmentNotice("");
    let result;
    try {
      result = await readAttachedFiles(fileList, attachedPapers.length, controller.signal);
    } catch {
      if (!controller.signal.aborted && generation === composerGenerationRef.current) {
        setAttachmentNotice("Could not read the attachment. Please retry.");
      }
      return;
    } finally {
      if (attachmentReadsRef.current.delete(controller)) {
        setReadingAttachments(attachmentReadsRef.current.size > 0);
      }
    }
    if (controller.signal.aborted || generation !== composerGenerationRef.current) return;
    const { attached, skippedType, skippedSize, failedRead } = result;
    if (attached.length) {
      setAttachedPapers((prev) => [...prev, ...attached].slice(0, MAX_ATTACHED_FILES));
    }
    const notices = [];
    const skipped = skippedType + skippedSize;
    if (skipped > 0) notices.push(`Skipped ${skipped} file${skipped === 1 ? "" : "s"}: use PDF or Word under 10 MB, or .txt, .md or .tex under 200 KB.`);
    if (failedRead > 0) notices.push(`Could not read ${failedRead} file${failedRead === 1 ? "" : "s"}. Try again, attach a text version, or send without it.`);
    if (notices.length) setAttachmentNotice(notices.join(" "));

  }, [attachedPapers.length]);

  const removeAttachment = useCallback((id) => {
    setAttachedPapers((prev) => prev.filter((paper) => paper.id !== id));
  }, []);

  const openProfile = async (authorId) => {
    setProfileNotice("");
    try {
      await persistSessionNow();
      postToBridge({ type: BRIDGE_MSG.OPEN_PERSON, authorId: Number(authorId) });
      if (!inIframe) setProfileNotice("Open this from the graph to view the profile.");
    } catch { /* Keep the current chat open for retry. */ }
  };

  const savePerson = async (candidate, ranked) => {
    const authorId = Number(candidate.author_id);
    const person = {
      authorId,
      name: candidate.name,
      affiliation: candidate.affiliation,
      intent,
      query: currentQuery,
      savedAt: new Date().toISOString(),
      source: "matrix",
    };
    if (!inIframe) {
      try {
        await accountSavedPeople("", { method: "PUT", body: JSON.stringify(person) });
        const data = await accountSavedPeople();
        setSavedPeople(data.people || []);
        setSavedPeopleReady(true);
        setProfileNotice("Saved to your account.");
      } catch (error) { setProfileNotice(error.message); }
      return;
    }
    postToBridge({
      type: BRIDGE_MSG.SAVE_PERSON,
      person,
    });
    setSavedPeople((prev) => [person, ...prev.filter((item) => Number(item.authorId) !== authorId)]);
    setSavedPeopleReady(true);
    setProfileNotice("Saved on this device. Account sync status is shown below.");
  };

  const graphFilters = inIframe && inBridgeIframe() ? graphExploreFilters(exploreFilters, contextChoices, aid) : null;
  const graphFilterKey = graphFilters ? JSON.stringify(graphFilters) : null;
  const unfinishedDraft = Boolean(inputValue.trim() || attachedPapers.length || readingAttachments || queuedFollowUp);
  graphSearchTarget.current = openingSession || isLoading || unfinishedDraft ? null : graphFilterKey;

  const openGraphSearch = async () => {
    if (!graphFilters || graphSearchPending.current || sessionNavigationRef.current) return;
    if (!matrixUserToken) {
      setProfileNotice("Sign in to save this chat before opening the graph.");
      return;
    }
    if (unfinishedDraft) {
      setProfileNotice("Send or clear your draft and attachments before opening the graph.");
      return;
    }
    const generation = composerGenerationRef.current;
    const snapshot = sessionSnapshotRef.current;
    const fingerprint = sessionFingerprint(snapshot.messages, snapshot.state);
    graphSearchPending.current = true;
    setOpeningGraphSearch(true);
    try {
      const sessionId = await persistSessionNow();
      const latest = sessionSnapshotRef.current;
      if (sessionId && sessionId === currentSessionIdRef.current && generation === composerGenerationRef.current &&
          !sessionNavigationRef.current && graphSearchTarget.current === graphFilterKey &&
          sessionFingerprint(latest.messages, latest.state) === fingerprint) {
        postToBridge({ type: BRIDGE_MSG.EXPLORE, filters: graphFilters });
      }
    } catch {
      setProfileNotice("Could not save this conversation. Please retry before opening the graph.");
    } finally {
      graphSearchPending.current = false;
      setOpeningGraphSearch(false);
    }
  };

  const activeReply = [PHASE.GENERATING, PHASE.SEARCHING, PHASE.RERANKING].includes(phase);
  const keepChatOpen = () => {
    setExitStage(null);
    postToBridge({type: BRIDGE_MSG.CLOSE_STATUS, state: "cancelled"});
  };
  const confirmExit = () => {
    if (activeReply) handleStop();
    setQueuedFollowUp("");
    cancelAttachmentReads();
    setExitStage("saving");
  };

  // Commit an interrupted turn (including its Stop marker) before taking the
  // session snapshot. A failed save leaves the original draft available.
  useEffect(() => {
    if (exitStage !== "saving") return;
    let current = true;
    postToBridge({type: BRIDGE_MSG.CLOSE_STATUS, state: "saving"});
    persistSessionNow().then(() => {
      if (current) postToBridge({type: BRIDGE_MSG.RETURN_TO_GRAPH});
    }).catch(() => {
      if (!current) return;
      setExitStage(null);
      postToBridge({type: BRIDGE_MSG.CLOSE_FAILED});
    });
    return () => { current = false; };
  }, [exitStage, persistSessionNow]);

  useEffect(() => {
    if (!inIframe) return;
    const onClose = event => {
      if (event.source !== window.parent || !isBridgeOrigin(event.origin) || event.data?.type !== BRIDGE_MSG.REQUEST_CLOSE) return;
      if (exitStage === "saving") return;
      if (unfinishedDraft || activeReply || attachmentReadsRef.current.size) {
        postToBridge({type: BRIDGE_MSG.CLOSE_STATUS, state:"review"});
        setExitStage("review");
      } else {
        setExitStage("saving");
      }
    };
    window.addEventListener("message", onClose);
    return () => window.removeEventListener("message", onClose);
  }, [inIframe, unfinishedDraft, activeReply, exitStage]);

  const unsavePerson = async (authorId) => {
    if (!inIframe) {
      try {
        await accountSavedPeople(`/${Number(authorId)}`, { method: "DELETE", body: JSON.stringify({ deletedAt: new Date().toISOString() }) });
        const data = await accountSavedPeople();
        setSavedPeople(data.people || []);
      } catch (error) { setProfileNotice(error.message); }
      return;
    }
    postToBridge({ type: BRIDGE_MSG.UNSAVE_PERSON, authorId: Number(authorId) });
    setSavedPeople((prev) => prev.filter((person) => Number(person.authorId) !== Number(authorId)));
  };

  const openReportModal = (page, seed = "") => {
    setReportPageContext(page);
    setReportFeedback(seed);
    setReportStatus("");
    setReportModalOpen(true);
  };

  const closeReportModal = () => {
    if (reportSubmitting) return;
    setReportModalOpen(false);
  };

  const handleSubmitReport = async () => {
    const feedbackText = reportFeedback.trim();
    if (!feedbackText || reportSubmitting) return;
    setReportSubmitting(true);
    setReportStatus("");
    try {
      await submitErrorReport({
        project: "cm4ai-bot",
        page: reportPageContext,
        reportFolder: "matrix_error",
        feedback: feedbackText,
        currentUrl: window.location.href,
        userAgent: navigator.userAgent,
        context: {
          aid,
          intent,
          phase,
          current_query: currentQuery || null,
          candidate_count: candidates.length,
          top_candidate_id: candidates[0]?.author_id || null,
        },
      });
        setReportStatus("Thanks! Your feedback has been recorded.");
      setReportFeedback("");
      setTimeout(() => {
        setReportModalOpen(false);
        setReportStatus("");
      }, 900);
    } catch (error) {
      setReportStatus(`Submission failed: ${error.message}`);
    } finally {
      setReportSubmitting(false);
    }
  };

  useEffect(() => {
    const onKey = (event) => {
      if (event.key !== "Escape") return;
      setRailOpen((open) => {
        if (!narrowLayout || !open) return open;
        try {
          sessionStorage.setItem(MOBILE_RAIL_STORAGE_KEY, "closed");
        } catch {
          // Ignore storage failures; the rail still closes.
        }
        return false;
      });
      setPendingConfirm(null);
      setReportModalOpen((open) => (reportSubmitting ? open : false));
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [narrowLayout, reportSubmitting]);

  if (!uiReady) {
    return <ChatStartup reconnecting={reconnecting} error={startupError} onRetry={() => setStartupAttempt(attempt => attempt + 1)} />;
  }

  const hasActiveConversation = messages.length > 0 || candidates.length > 0 || phase !== PHASE.IDLE;
  const shellClass = ["app-container", hasActiveConversation ? "has-active-conversation" : "", inIframe ? "is-embedded" : ""].filter(Boolean).join(" ");
  const hasResultWorkspace = candidates.length > 0 || phase === PHASE.SEARCHING || phase === PHASE.RERANKING;
  const workspaceClass = "conversation-only";
  const selectedContextNames = contextPeople.map((person) => person.name);
  const inlineResults = hasResultWorkspace ? (
    <ResultsWorkspace
      candidates={candidates}
      validationStatus={shortlistStatus}
      onRetryValidation={() => setShortlistAttempt(value => value + 1)}
      rerankedMap={rerankedMap}
      phase={phase}
      currentQuery={currentQuery}
      savedIds={savedIds}
      isCollaboratorSearch={searchIntent === "collaborator"}
      heading={shortlistKind === "researchers" ? "Researchers" : ""}
      teamNames={selectedContextNames}
      selectionDisabled={isLoading}
      onOpenProfile={openProfile}
      onSave={savePerson}
      onUnsave={unsavePerson}
      onRetryNotes={handleRetryNotes}
      rerankError={rerankError}
    />
  ) : null;

  const showRail = railOpen || !narrowLayout;
  const retryHistory = failedHistoryTarget && !sessionStatus.error;
  const historyStatus = retryHistory
    ? { ...sessionStatus, error: "Could not load that chat.", conflict: false } : sessionStatus;

  return (
    <div className={shellClass}>
      {showRail && (
        <HistorySidebar
          sessions={sessions}
          currentSessionId={currentSessionId}
          sessionStatus={historyStatus}
          signedIn={Boolean(matrixUserToken)}
          isLoading={isLoading}
          expanded={railOpen}
          overlay={narrowLayout && railOpen}
          onToggle={() => persistRail(!railOpen)}
          onNewSession={() => requestSessionChange({ type: "new" })}
          onRetry={retryHistory ? () => requestSessionChange(failedHistoryTarget) : retrySession}
          onRemoveSession={requestRemoveSession}
          onSelectSession={(sessionId) => {
            if (narrowLayout) setRailOpen(false);
            handleSelectSession(sessionId);
          }}
        />
      )}
      {narrowLayout && railOpen && (
        <button type="button" className="rail-scrim" aria-label="Close sidebar" onClick={() => persistRail(false)} />
      )}

      <div className="matrix-stage">
      <FocalAuthorBar
        authorInfo={authorInfo}
        seekerName={seekerName}
        profileContextEnabled={linked}
        sessionStatus={sessionStatus}
        matrixUserToken={matrixUserToken}
        showSidebarToggle={narrowLayout && !railOpen}
        onOpenFocal={() => openProfile(aid)}
        onToggleSidebar={() => persistRail(true)}
      />

      {contextOpen && <ConversationContextDialog
        linked={linked} aid={aid} authorInfo={authorInfo} seekerName={seekerName}
        choices={contextChoices} onChoices={setContextChoices} onOpenProfile={openProfile} people={contextPeople}
        workingContext={workingContext} attachments={attachedPapers} onClose={() => setContextOpen(false)} />}

      {openingSession && <div className="chat-startup-status" role="status">Opening chat…</div>}
      <div className={`workspace ${workspaceClass}`} hidden={openingSession}>
        <ChatPane
          starters={starters}
          starterStatus={starterSuggestions.status}
          onRetryStarters={starterSuggestions.retry}
          profileName={linked ? authorInfo?.name || "" : ""}
          linkedResearcher={linked}
          contextOpen={contextOpen}
          onManageContext={() => setContextOpen(true)}
          selectedProfilePaperCount={linked && contextChoices.publicationScope === "selected"
            ? ownPublicationChoices(contextChoices, aid).selectedPapers.length : null}
          messages={messages}
          phase={phase}
          statusLabel={agentStatus}
          isLoading={isLoading}
          canStop={canStop}
          inputValue={inputValue}
          setInputValue={editComposer}
          attachedPapers={attachedPapers}
          readingAttachments={readingAttachments}
          attachmentNotice={attachmentNotice}
          onCancelAttachmentReads={cancelAttachmentReads}
          onDismissAttachmentNotice={() => setAttachmentNotice("")}
          onAttachFiles={handleAttachFiles}
          onRemoveAttachment={removeAttachment}
          savedPeople={savedPeople}
          contextPeople={contextPeople}
          contextPersonIds={contextPersonIds}
          onRemoveContextPerson={removeContextPerson}
          intent={intent}
          onAddContextPerson={addContextPerson}
          onSavePerson={savePerson}
          onUseStarter={handleUseStarter}
          resultsWorkspace={inlineResults}
          graphSearchAction={graphFilters && (
            <CoauthorMapAction filters={graphFilters}
              name={String(aid) === graphFilters.author_id ? authorInfo?.name :
                contextPeople.find(person => String(person.authorId) === graphFilters.author_id)?.name}
              busy={openingGraphSearch} disabled={isLoading} onOpen={openGraphSearch} />
          )}
          notice={savedSyncNotice || profileNotice}
          onDismissNotice={() => savedSyncNotice ? setSavedSyncNotice("") : setProfileNotice("")}
          suggestedPrompts={suggestedPrompts}
          draftPrompts={graphHandoffDraftPrompts}
          searchPlan={phase === PHASE.AWAITING_CONFIRM && currentQuery ? {
            query: currentQuery,
            intent,
            contextCount: contextPersonIds.length,
            question: researchPlan?.question || "",
            fields: researchPlan?.fields || null,
            affiliationFilters: researchPlan?.affiliation_filters || [],
          } : null}
          onConfirmSearchPlan={handleConfirmSearchPlan}
          onClearSearchContext={clearSearchContext}
          queuedFollowUp={queuedFollowUp}
          onSend={handleSend}
          onStop={handleStop}
          onRetry={handleSend}
          onReport={(content) => openReportModal("author-info", content)}
        />

      </div>
      </div>

      <ExitChatDialog stage={exitStage} activeReply={activeReply} draft={unfinishedDraft}
        onKeep={keepChatOpen} onLeave={confirmExit} />
      <ConfirmPopover
        open={Boolean(pendingConfirm)}
        title={pendingConfirm?.type === "remove" ? "Remove this chat?" : pendingConfirm?.type === "switch" ? "Switch sessions?" : "Start a new session?"}
        body={pendingConfirm?.type === "remove" ? "It will no longer appear in your chat history." : "This stops the current search."}
        confirmLabel={pendingConfirm?.type === "remove" ? "Remove" : pendingConfirm?.type === "switch" ? "Switch" : "Start new"}
        cancelLabel={pendingConfirm?.type === "remove" ? "Cancel" : "Keep going"}
        onConfirm={confirmPending}
        onCancel={() => setPendingConfirm(null)}
      />

      <ReportModal
        open={reportModalOpen}
        pageContext={reportPageContext}
        feedback={reportFeedback}
        status={reportStatus}
        submitting={reportSubmitting}
        onFeedbackChange={setReportFeedback}
        onClose={closeReportModal}
        onSubmit={handleSubmitReport}
      />
    </div>
  );
}
