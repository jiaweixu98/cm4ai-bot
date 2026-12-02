import { useEffect, useRef } from "react";

export default function ExitChatDialog({ stage, activeReply, draft, onKeep, onLeave }) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    if (stage && !dialog.open) dialog.showModal();
    if (!stage && dialog.open) dialog.close();
  }, [stage]);
  const saving = stage === "saving";
  const discard = activeReply ? (draft ? "Stop and discard draft" : "Stop and leave") : (draft ? "Discard draft and leave" : "Return to graph");
  return (
    <dialog ref={ref} className="exit-chat-dialog" aria-labelledby="exit-chat-title"
      aria-describedby="exit-chat-detail" onCancel={event => { event.preventDefault(); if (!saving) onKeep(); }}>
      <h2 id="exit-chat-title">{saving ? "Saving chat…" : "Return to the graph?"}</h2>
      <p id="exit-chat-detail">{saving ? "Saving your conversation before returning to the map." :
        [activeReply && "Leaving stops the response in progress.", draft && "Your unsent message and attachments will be discarded.",
          "Sent messages will stay in your chat history."].filter(Boolean).join(" ")}</p>
      {!saving && <div className="confirm-popover-actions">
        <button autoFocus type="button" className="ghost-btn" onClick={onKeep}>Keep chatting</button>
        <button type="button" className="ghost-btn danger" onClick={onLeave}>{discard}</button>
      </div>}
    </dialog>
  );
}
