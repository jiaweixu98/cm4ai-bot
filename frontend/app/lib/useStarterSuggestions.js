import { useEffect, useRef, useState } from "react";
import { fetchStarterSuggestions, starterKeys } from "./starterSuggestions.mjs";

export function useStarterSuggestions(fallback, input, token, enabled) {
  const inputKey = JSON.stringify(input);
  const [result, setResult] = useState(null);
  const [attempt, setAttempt] = useState(0);
  const lastSuccess = useRef(null);
  useEffect(() => {
    if (!enabled || !token) return;
    const previous = lastSuccess.current;
    if (previous && previous.token === token && previous.inputKey === inputKey && previous.expires > Date.now()) {
      setResult(previous);
      return;
    }
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      setResult({token, inputKey, status:"loading"});
      try {
        const workflows = await fetchStarterSuggestions(JSON.parse(inputKey), token, controller.signal);
        if (controller.signal.aborted) return;
        lastSuccess.current = {token, inputKey, workflows, status:"ready", expires:Date.now() + 30 * 60_000};
        setResult(lastSuccess.current);
      } catch {
        if (!controller.signal.aborted) setResult({token, inputKey, status:"unavailable"});
      }
    }, 350);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [inputKey, token, enabled, attempt]);

  const current = result?.token === token && result.inputKey === inputKey ? result : null;
  const workflows = current?.workflows;
  const cards = fallback.map((card, index) => {
    const workflowKey = starterKeys[index];
    const generated = workflows?.[workflowKey];
    return {...card, workflowKey, ...(generated ? {description:generated.description, prompt:generated.question} : {})};
  });
  return {cards, workflows, inputKey, status:current?.status, retry:() => setAttempt(n => n+1)};
}
