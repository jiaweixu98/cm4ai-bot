export const RESULT_LIMIT = 8;
// Structured agent answers allow ten cards, including "my top 10 coauthors".
export const AGENT_RESULT_LIMIT = 10;
export const CHAT_WINDOW = 80;

export function relativeTime(value) {
  if (!value) return "";
  const date = new Date(value);
  if (Number.isNaN(date.getTime())) return "";
  const delta = Date.now() - date.getTime();
  const minutes = Math.round(delta / 60000);
  if (minutes < 1) return "Just now";
  if (minutes < 60) return `${minutes}m ago`;
  const hours = Math.round(minutes / 60);
  if (hours < 24) return `${hours}h ago`;
  const days = Math.round(hours / 24);
  if (days < 7) return `${days}d ago`;
  return date.toLocaleDateString();
}

export function normalizeMessage(message, index) {
  return {
    id: message?.id || `msg-${index}-${message?.role || "assistant"}`,
    role: message?.role === "user" ? "user" : "assistant",
    content: String(message?.content || ""),
    at: message?.at || null,
    stopped: Boolean(message?.stopped),
    ...(message?.hasResults ? { hasResults: true } : {}),
    ...(Array.isArray(message?.citations) && message.citations.length > 0
      ? { citations: message.citations.slice(0, 40) }
      : {}),
  };
}

export function stageForPhase(phase) {
  if (phase === "generating") return { step: 1, label: "Reading your request…" };
  if (phase === "searching") return { step: 2, label: "Searching…" };
  if (phase === "explaining") return { step: 3, label: "Writing notes…" };
  return { step: 0, label: "" };
}
