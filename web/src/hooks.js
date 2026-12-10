import { useCallback, useEffect, useLayoutEffect, useRef, useState, useSyncExternalStore } from 'react';
import { app, getVersion, subscribe } from './engine.js';

// Stan silnika: komponent przerysowuje sie przy kazdym emit() (co 250 ms i po akcjach)
export function useApp() {
  useSyncExternalStore(subscribe, getVersion);
  return app;
}

// Routing po hashu: '#/groove' -> 'groove'
const readHash = () => location.hash.replace(/^#\/?/, '');
export function useHash() {
  const [h, setH] = useState(readHash);
  useEffect(() => {
    const on = () => setH(readHash());
    window.addEventListener('hashchange', on);
    return () => window.removeEventListener('hashchange', on);
  }, []);
  return h;
}
export const go = (route) => { location.hash = '#/' + route; };

// Szerokosc elementu w px (ResizeObserver); wykresy SVG maja viewBox 1:1 z kontenerem
export function useWidth(fallback = 350) {
  const [w, setW] = useState(fallback);
  const obs = useRef(null);
  const ref = useCallback((el) => {
    obs.current?.disconnect();
    if (!el) return;
    setW(Math.round(el.clientWidth) || fallback);
    obs.current = new ResizeObserver(([e]) => setW(Math.round(e.contentRect.width) || fallback));
    obs.current.observe(el);
  }, [fallback]);
  useEffect(() => () => obs.current?.disconnect(), []);
  return [ref, w];
}

// Petla requestAnimationFrame (fn dostaje timestamp); zawsze najnowsza wersja fn
export function useRaf(fn) {
  const f = useRef(fn);
  useLayoutEffect(() => { f.current = fn; });
  useEffect(() => {
    let id = 0;
    const loop = (now) => { f.current(now); id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, []);
}

// Okresowe zadanie (np. odpytywanie serwera), takze od razu po zamontowaniu
export function useInterval(fn, ms) {
  const f = useRef(fn);
  useLayoutEffect(() => { f.current = fn; });
  useEffect(() => {
    f.current();
    const id = setInterval(() => f.current(), ms);
    return () => clearInterval(id);
  }, [ms]);
}
