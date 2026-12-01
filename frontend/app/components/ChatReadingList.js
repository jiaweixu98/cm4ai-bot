import { useMemo, useRef } from "react";
import { citedPapers, makeReadingListRis } from "../lib/chatReadingList.mjs";
import styles from "./ChatReadingList.module.css";

export default function ChatReadingList({ messages }) {
  const papers = useMemo(() => citedPapers(messages), [messages]);
  const dialog = useRef(null);
  if (!papers.length) return null;

  function download() {
    const blob = new Blob([makeReadingListRis(papers)], { type: "application/x-research-info-systems;charset=utf-8" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob);
    link.download = "ask-talentkg-reading-list.ris";
    document.body.appendChild(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  }

  return (
    <div className={styles.toolbar}>
      <button type="button" className="ghost-btn" aria-haspopup="dialog" onClick={() => dialog.current.showModal()}>
        Cited papers ({papers.length})
      </button>
      <dialog ref={dialog} className={styles.dialog} aria-labelledby="cited-papers-title">
        <header className={styles.header}>
          <h2 id="cited-papers-title">Papers cited in this chat</h2>
          <form method="dialog"><button className="ghost-btn">Close</button></form>
        </header>
        <ol className={styles.list}>
          {papers.map(paper => (
            <li key={paper.key}>
              {paper.url ? <a href={paper.url} target="_blank" rel="noopener noreferrer">{paper.title}</a> : paper.title}
              {(paper.year || paper.replies > 1) && <small>{[paper.year, paper.replies > 1 && `Cited in ${paper.replies} replies`].filter(Boolean).join(" · ")}</small>}
            </li>
          ))}
        </ol>
        <footer className={styles.footer}>
          <button type="button" className="ghost-btn" onClick={download}>Download references (.ris)</button>
        </footer>
      </dialog>
    </div>
  );
}
