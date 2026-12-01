import { useState } from "react";
import { FormattedText } from "../lib/formatMessage";
import { relativeTime } from "../lib/matrixUi";
import { paperTitle } from "../lib/personaConfig";
import { IconCopy, IconFlag, IconRetry } from "./icons";

export default function MessageBubble({
  message,
  onCopy,
  onRetry,
  onReport,
}) {
  const full = String(message.content || "");
  const [copied, setCopied] = useState(false);

  const handleCopy = async () => {
    try {
      await navigator.clipboard.writeText(full);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1200);
    } catch {
      onCopy?.(full);
    }
  };

  return (
    <div className={`message message-${message.role} ${message.stopped ? "is-stopped" : ""}`}>
      <div className={`message-avatar message-avatar-${message.role}`} aria-hidden="true">
        {message.role === "assistant" ? "KG" : "You"}
      </div>
      <div className="message-stack">
        <div className={`message-bubble message-bubble-${message.role}`}>
          <FormattedText content={full} citations={message.role === "assistant" ? message.citations : undefined} />
          {message.citations?.length > 0 && (
            <ol className="msg-sources">
              {message.citations.map((source, index) => (
                <li key={source.evidence_id || index}>
                  {source.url ? (
                    <a href={source.url} target="_blank" rel="noopener noreferrer">{paperTitle(source)}</a>
                  ) : (
                    paperTitle(source)
                  )}
                  {source.year && <span className="msg-source-year"> ({source.year})</span>}
                </li>
              ))}
            </ol>
          )}
        </div>
        <div className="message-meta">
          {message.at && <time dateTime={new Date(message.at).toISOString()}>{relativeTime(message.at)}</time>}
          <div className="message-actions">
            <button type="button" className="msg-action" onClick={handleCopy} aria-label="Copy message">
              <IconCopy />
              {copied ? "Copied" : "Copy"}
            </button>
            {message.role === "user" && (
              <button type="button" className="msg-action" disabled={!onRetry} onClick={() => onRetry(message.content)} aria-label="Retry">
                <IconRetry />
                Retry
              </button>
            )}
            {message.role === "assistant" && (
              <button type="button" className="msg-action" onClick={() => onReport(message.content)} aria-label="Report this reply">
                <IconFlag />
                Report
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
