import { useEffect, useRef, useState } from "react";

/** Calls `fn` every `intervalMs` while `enabled`, pausing when the tab is hidden. */
export function usePolling<T>(fn: () => Promise<T>, intervalMs: number, enabled = true) {
  const [data, setData] = useState<T | null>(null);
  const [error, setError] = useState<Error | null>(null);
  const fnRef = useRef(fn);
  fnRef.current = fn;

  useEffect(() => {
    if (!enabled) return;
    let cancelled = false;
    let timer: ReturnType<typeof setTimeout>;
    const tick = async () => {
      if (document.visibilityState === "visible") {
        try {
          const value = await fnRef.current();
          if (!cancelled) {
            setData(value);
            setError(null);
          }
        } catch (e) {
          if (!cancelled) setError(e as Error);
        }
      }
      if (!cancelled) timer = setTimeout(tick, intervalMs);
    };
    tick();
    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [intervalMs, enabled]);

  return { data, error };
}
