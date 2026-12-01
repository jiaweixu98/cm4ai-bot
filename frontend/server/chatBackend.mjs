// Browser requests stay on the Chat origin. Next uses this upstream for its
// filesystem handlers and the remaining FastAPI rewrites.
export function chatBackendUrl() {
  const port = process.env.MATRIX_BACKEND_PORT || "8100";
  return (process.env.MATRIX_BACKEND_URL || `http://127.0.0.1:${port}`).replace(/\/$/, "");
}
