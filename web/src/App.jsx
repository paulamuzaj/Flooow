import { useEffect, useRef } from 'react';
import { app, start } from './engine.js';
import { useApp, useHash } from './hooks.js';
import { t } from './lib/i18n.js';
import Teraz from './screens/Teraz.jsx';
import Utwor from './screens/Utwor.jsx';
import Groove from './screens/Groove.jsx';
import Sesja from './screens/Sesja.jsx';
import Zrodlo from './screens/Zrodlo.jsx';
import Dj from './screens/Dj.jsx';

const ROUTES = { teraz: Teraz, utwor: Utwor, groove: Groove, sesja: Sesja, zrodlo: Zrodlo, dj: Dj };
const NAV = [
  ['teraz', 'nav.teraz'], ['utwor', 'nav.utwor'], ['sesja', 'nav.sesja'],
  ['dj', 'nav.dj', 'nav-dj'], ['zrodlo', 'nav.zrodlo', 'nav-extra'],
];

export default function App() {
  useApp();
  const hash = useHash();
  let name = hash || (app.source ? 'teraz' : 'zrodlo');
  if (!ROUTES[name]) name = 'teraz';
  const routeRef = useRef(name);
  routeRef.current = name;
  const screenRef = useRef(null);

  useEffect(() => { start(() => routeRef.current); }, []);

  // Na telefonie Zrodlo to ekran bez nawigacji; na laptopie boczny pasek zostaje
  useEffect(() => {
    document.body.classList.toggle('route-zrodlo', name === 'zrodlo');
    if (screenRef.current) screenRef.current.scrollTop = 0;
  }, [name]);

  const navName = name === 'groove' ? 'teraz' : name;   // szczegoly groove = czesc ekranu TERAZ
  const Screen = ROUTES[name];

  return (
    <>
      <main id="screen" ref={screenRef}>
        {app.bootError ? <div className="empty">{t('noServer')}</div>
          : app.config ? <Screen key={name} /> : null}
      </main>
      <nav id="nav">
        <span className="nav-brand">NEUROLISTEN</span>
        {NAV.map(([id, key, cls]) => (
          <a key={id} href={`#/${id}`} className={cls} aria-current={id === navName ? 'page' : undefined}>{t(key)}</a>
        ))}
      </nav>
    </>
  );
}
