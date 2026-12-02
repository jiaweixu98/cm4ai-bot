// A cold catalog can briefly return proxy 500/502/503 responses before it listens.
// Retry only bootstrap GETs. All reads share the component's lifetime and deadline.
const BACKOFF_MS = [1000, 2000, 4000, 6000, 8000, 8000];
export const STARTUP_DEADLINE_MS = 32000;

export function httpReadError(message, status) {
  return Object.assign(new Error(message), {status});
}

function waitForRetry(ms, signal) {
  signal.throwIfAborted();
  return new Promise((resolve, reject) => {
    const onAbort = () => {
      clearTimeout(timer);
      reject(signal.reason);
    };
    const timer = setTimeout(() => {
      signal.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    signal.addEventListener('abort', onAbort, {once:true});
  });
}

export async function retryStartupRead(read, signal, onRetry) {
  for (let attempt = 0; ; attempt++) {
    signal.throwIfAborted();
    try {
      return await read();
    } catch (error) {
      const transient = error instanceof TypeError || [408, 500, 502, 503, 504].includes(error.status);
      if (signal.aborted || !transient || attempt >= BACKOFF_MS.length) throw error;
      onRetry();
      await waitForRetry(BACKOFF_MS[attempt], signal);
    }
  }
}
