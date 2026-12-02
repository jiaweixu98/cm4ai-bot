export const BRIDGE_MSG = {
  EXPLORE: "bridge2ai-explore",
  PROFILE_UPDATED: "bridge2ai-profile-updated",
  OPEN_PERSON: "bridge2ai-open-person",
  SAVE_PERSON: "bridge2ai-save-person",
  UNSAVE_PERSON: "bridge2ai-unsave-person",
  RESEARCH_INTERESTS: "bridge2ai-research-interests",
  EDIT_INTERESTS: "bridge2ai-edit-interests",
  REQUEST_SAVED: "bridge2ai-request-saved",
  SAVED_PEOPLE: "bridge2ai-saved-people",
  OPEN_PERSON_RESULT: "bridge2ai-open-person-result",
  RETURN_TO_GRAPH: "bridge2ai-return-to-graph",
  REQUEST_CLOSE: "bridge2ai-request-close",
  CLOSE_STATUS: "bridge2ai-close-status",
  CLOSE_FAILED: "bridge2ai-close-failed",
};

// Production serves Graph and Chat on the same origin. Separate deployments
// can name their graph origins when building the frontend.
function allowedGraphOrigins() {
  const origins = new Set([window.location.origin]);
  const configured = process.env.NEXT_PUBLIC_GRAPH_ORIGINS || "";
  for (const entry of configured.split(",")) {
    try {
      const url = new URL(entry.trim());
      if (["https:", "http:"].includes(url.protocol)) origins.add(url.origin);
    } catch { /* Ignore empty or malformed configuration entries. */ }
  }
  if (["localhost", "127.0.0.1"].includes(window.location.hostname)) {
    for (const host of ["localhost", "127.0.0.1"]) {
      for (const port of [4173, 5173]) origins.add(`http://${host}:${port}`);
    }
  }
  return origins;
}

function parentGraphOrigin() {
  if (typeof window === "undefined" || window.parent === window) return null;
  let parentOrigin;
  try {
    // Same-origin frames also work when a browser suppresses its referrer.
    parentOrigin = window.parent.location.origin;
  } catch {
    try { parentOrigin = new URL(document.referrer).origin; } catch { return null; }
  }
  return allowedGraphOrigins().has(parentOrigin) ? parentOrigin : null;
}

export function inBridgeIframe() {
  return Boolean(parentGraphOrigin());
}

export function postToBridge(payload) {
  const origin = parentGraphOrigin();
  if (origin) window.parent.postMessage(payload, origin);
}

export function graphPagePath(path) {
  if (typeof window !== 'undefined' && window.location.port === '3100') {
    const url=new URL(path,window.location.origin);
    url.port='4173';
    return url.toString();
  }
  return path;
}

export function isBridgeOrigin(origin) {
  return Boolean(origin) && origin === parentGraphOrigin();
}
