import CandidateCard from "./CandidateCard";
import { stageForPhase } from "../lib/matrixUi";

export default function ResultsWorkspace({
  copy,
  candidates,
  validationStatus,
  onRetryValidation,
  rerankedMap,
  phase,
  currentQuery,
  savedIds,
  isCollaboratorSearch,
  heading = "",
  teamNames = [],
  onOpenProfile,
  onSave,
  onUnsave,
  onRetryNotes,
  rerankError,
  selectionDisabled,
}) {
  const stage = stageForPhase(phase);
  const resultHeading = heading || (isCollaboratorSearch ? "Potential collaborators" : "Potential mentors");

  if (candidates.length && validationStatus !== "ready") {
    return (
      <section className="results-pane inline-results-pane" aria-label={resultHeading}>
        {validationStatus === "failed" ? <>
          <p role="alert">Couldn’t check the publications for this shortlist.</p>
          <button type="button" className="ghost-btn" onClick={onRetryValidation}>Retry shortlist</button>
        </> : <p role="status">Checking shortlist publications…</p>}
      </section>
    );
  }
  return (
    <section className="results-pane inline-results-pane" aria-live="polite">
      {candidates.length === 0 && (phase === "searching" || phase === "explaining") ? (
        <div className="results-header">
          {currentQuery && <div className="query-text">{currentQuery}</div>}
          <div className="stage-progress">
            <div className="progress-text">{stage.label || "Searching…"}</div>
            <div className="progress-bar-container">
              <div className="progress-bar-fill is-indeterminate" />
            </div>
          </div>
          <div className="skeleton-stack" aria-hidden="true">
            {[0, 1, 2].map((key) => (
              <div key={key} className="skeleton-card" />
            ))}
          </div>
        </div>
      ) : candidates.length > 0 ? (
        <>
          <div className="results-header">
            <h2>{resultHeading} <span className="count-badge">{candidates.length}</span></h2>
            {currentQuery && <div className="query-text">For {currentQuery}</div>}
            {phase === "explaining" && (
              <div className="stage-progress">
                <div className="progress-text">{stage.label}</div>
                <div className="progress-bar-container">
                  <div className="progress-bar-fill is-indeterminate" />
                </div>
              </div>
            )}
            {rerankError && phase !== "explaining" && (
              <div className="stage-progress">
                <div className="progress-text">Notes failed to load.</div>
                <button type="button" className="ghost-btn" onClick={onRetryNotes} disabled={selectionDisabled}>
                  Retry notes
                </button>
              </div>
            )}
          </div>
          <div className="results-list">
            {candidates.map((candidate, index) => (
              <CandidateCard
                key={candidate.author_id}
                candidate={candidate}
                ranked={rerankedMap[candidate.author_id]}
                pending={phase === "explaining" && !rerankedMap[candidate.author_id]}
                index={index}
                copy={copy}
                intent={isCollaboratorSearch ? "collaborator" : "mentor"}
                currentQuery={currentQuery}
                teamNames={isCollaboratorSearch ? teamNames : []}
                saved={savedIds.has(Number(candidate.author_id))}
                onOpenProfile={onOpenProfile}
                onSave={onSave}
                onUnsave={onUnsave}
              />
            ))}
          </div>
        </>
      ) : null}
    </section>
  );
}
