// Browser requests stay on the Chat origin. Next uses this upstream for its
// filesystem handlers and the remaining FastAPI rewrites.
export function chatBackendUrl() {
  const port = process.env.MATRIX_BACKEND_PORT || "8100";
  return (process.env.MATRIX_BACKEND_URL || `http://127.0.0.1:${port}`).replace(/\/$/, "");
}

export function graphBackendUrl() {
  const port = process.env.NODE_ENV === "production" ? "5173" : "4173";
  return (process.env.GRAPH_BACKEND_URL || `http://127.0.0.1:${port}`).replace(/\/$/, "");
}
