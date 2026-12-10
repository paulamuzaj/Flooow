import { Fragment } from 'react';
import { app } from '../engine.js';
import { getLang, t } from '../lib/i18n.js';

// Przelacznik PL | EN
export function LangToggle() {
  const lang = getLang();
  return (
    <span className="lang" role="group" aria-label={t('langAria')}>
      {['pl', 'en'].map((l, i) => (
        <Fragment key={l}>
          {i > 0 && <span aria-hidden="true">|</span>}
          <button type="button" aria-pressed={l === lang} className={l === lang ? 'on' : ''} onClick={() => app.setLang(l)}>
            {l.toUpperCase()}
          </button>
        </Fragment>
      ))}
    </span>
  );
}

// Naglowek ekranu: marka + jezyk po lewej, dowolna tresc po prawej
export function Header({ children }) {
  return (
    <header className="hdr">
      <span className="hdr-l"><span className="brand">NEUROLISTEN</span><LangToggle /></span>
      {children}
    </header>
  );
}

export const Empty = ({ children, small }) => <div className={small ? 'empty small' : 'empty'}>{children}</div>;
