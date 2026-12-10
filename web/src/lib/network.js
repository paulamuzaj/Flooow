// Trojwymiarowa siec polaczen (port z projektu Main.dc.html).
// Klastry wezlow odpowiadaja wskaznikom: 0 pobudzenie, 1 nastroj, 2 synchronizacja, 3 przyjemnosc.
// Puls: z prawdziwego basu (gdy jest dzwiek na zywo) albo z zegara BPM.
function rng(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function fitCanvas(cv) {
  const dpr = window.devicePixelRatio || 1;
  const w = cv.clientWidth || 300, h = cv.clientHeight || 150;
  if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
    cv.width = Math.round(w * dpr);
    cv.height = Math.round(h * dpr);
  }
  const ctx = cv.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

export class BrainNetwork {
  constructor(canvas, nodes = 160) {
    this.cv = canvas;
    this.metrics = { a: 0, v: 0, e: 0, j: 0, bpm: 0 };
    this.bass = null;
    this.build(nodes);
  }

  setMetrics(m) { this.metrics = m; }
  setBass(level) { this.bass = level; }

  build(N) {
    const r = rng(7);
    const nodes = [];
    let guard = 0;
    while (nodes.length < N && guard < 20000) {
      guard++;
      const x = r() * 2 - 1, y = r() * 2 - 1, z = r() * 2 - 1;
      const q = x * x + (y / 0.78) ** 2 + (z / 1.15) ** 2;
      if (q > 1 || q < 0.38 || Math.abs(x) < 0.07 || y < -0.6) continue;
      nodes.push({ x: x * (1 - 0.1 * Math.max(0, -z)), y, z });
    }
    const centers = [
      { x: 0, y: 0.15, z: 0.95, c: 0 }, { x: 0, y: 0.75, z: 0, c: 1 },
      { x: 0.95, y: -0.2, z: 0.05, c: 2 }, { x: -0.95, y: -0.2, z: 0.05, c: 2 },
      { x: 0, y: -0.1, z: -1, c: 3 },
    ];
    nodes.forEach((n) => {
      let best = 0, bd = 1e9;
      centers.forEach((c, i) => {
        const d = (n.x - c.x) ** 2 + (n.y - c.y) ** 2 + (n.z - c.z) ** 2;
        if (d < bd) { bd = d; best = i; }
      });
      n.c = centers[best].c;
      n.adj = [];
    });
    const edges = [], seen = {};
    nodes.forEach((n, i) => {
      const ds = [];
      nodes.forEach((m, k) => { if (k !== i) ds.push([(n.x - m.x) ** 2 + (n.y - m.y) ** 2 + (n.z - m.z) ** 2, k]); });
      ds.sort((p, q) => p[0] - q[0]);
      for (let t = 0; t < 3; t++) {
        const k = ds[t][1], key = i < k ? i + '-' + k : k + '-' + i;
        if (!seen[key]) { seen[key] = 1; edges.push([i, k]); n.adj.push(k); nodes[k].adj.push(i); }
      }
    });
    this.nodes = nodes;
    this.edges = edges;
    this.pool = nodes.map((n, i) => (n.c === 2 ? i : -1)).filter((i) => i >= 0);
    this.pulses = [];
    this.lastBeat = -1;
    this.env = 0;
    this.prevBass = 0;
    this.lastBassBeat = 0;
  }

  fire(t, entr) {
    const count = Math.round(2 + 7 * entr);
    for (let p = 0; p < count; p++) {
      const from = this.pool[Math.floor(Math.random() * this.pool.length)];
      const nb = this.nodes[from].adj;
      if (nb.length) this.pulses.push({ from, to: nb[Math.floor(Math.random() * nb.length)], start: t, dur: 0.45, hops: 0 });
    }
  }

  // Zwraca obwiednie pulsu 0..1 (uzywana tez przez wykres obwiedni)
  draw(now) {
    const m = this.metrics;
    const t = now / 1000;
    const act = [m.a / 100, m.v / 100, m.e / 100, m.j / 100];
    const entr = act[2];

    if (this.bass != null) {
      // Prawdziwy bas: beat = narastajace zbocze powyzej progu, z okresem refrakcji
      const minGap = m.bpm > 0 ? (60 / m.bpm) * 0.5 : 0.25;
      if (this.bass > 0.6 && this.prevBass <= 0.6 && t - this.lastBassBeat > minGap) {
        this.lastBassBeat = t;
        this.fire(t, entr);
      }
      this.prevBass = this.bass;
      this.env = Math.max(this.bass, this.env * 0.9);
    } else if (m.bpm > 0) {
      const bps = m.bpm / 60, beatN = Math.floor(t * bps);
      if (beatN !== this.lastBeat) { this.lastBeat = beatN; this.fire(t, entr); }
      this.env = Math.pow(1 - (t * bps - beatN), 3);
    } else {
      this.env *= 0.9;
    }
    const env = this.env;

    const { ctx, w, h } = fitCanvas(this.cv);
    ctx.clearRect(0, 0, w, h);
    const ay = t * (0.06 + 0.22 * act[0]);
    const ax = -0.3 + 0.06 * Math.sin(t * 0.3);
    const cy0 = Math.cos(ay), sy0 = Math.sin(ay), cx0 = Math.cos(ax), sx0 = Math.sin(ax);
    // Telefon: przesuniete w prawo (etykieta stanu po lewej); szeroki ekran: wysrodkowane
    const R = Math.min(w * 0.34, h * 0.42), f = 3.2, cx = w * (w > 600 ? 0.5 : 0.58), cyc = h * 0.46;
    const P = this.nodes.map((n) => {
      const x1 = n.x * cy0 + n.z * sy0, z1 = -n.x * sy0 + n.z * cy0;
      const y1 = n.y * cx0 - z1 * sx0, z2 = n.y * sx0 + z1 * cx0;
      const sc = f / (f + z2);
      return { x: cx + x1 * R * sc, y: cyc - y1 * R * sc, near: Math.max(0, Math.min(1, (1.2 - z2) / 2.4)) };
    });

    ctx.lineWidth = 0.6;
    for (const e of this.edges) {
      const a = P[e[0]], b = P[e[1]];
      const ac = (act[this.nodes[e[0]].c] + act[this.nodes[e[1]].c]) / 2;
      const al = 0.04 + 0.26 * ((a.near + b.near) / 2) * (0.35 + 0.65 * ac);
      ctx.strokeStyle = `rgba(255,255,255,${al.toFixed(3)})`;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(b.x, b.y); ctx.stroke();
    }
    this.nodes.forEach((n, i) => {
      const p = P[i], ac = act[n.c];
      const beat = n.c === 2 ? env * 0.35 * entr : env * 0.08;
      const al = Math.min(1, 0.12 + 0.7 * ac * p.near + beat);
      const rad = 0.7 + 1.9 * p.near * (0.55 + 0.45 * ac) + (n.c === 2 ? env * 1.2 * entr : 0);
      ctx.fillStyle = `rgba(255,255,255,${al.toFixed(3)})`;
      ctx.beginPath(); ctx.arc(p.x, p.y, rad, 0, Math.PI * 2); ctx.fill();
    });

    const keep = [];
    for (const q of this.pulses) {
      const k = (t - q.start) / q.dur;
      if (k >= 1) {
        if (Math.random() < 0.25 + 0.5 * entr && q.hops < 4) {
          const nb = this.nodes[q.to].adj.filter((x) => x !== q.from);
          if (nb.length) keep.push({ from: q.to, to: nb[Math.floor(Math.random() * nb.length)], start: t, dur: q.dur, hops: q.hops + 1 });
        }
        continue;
      }
      keep.push(q);
      const a = P[q.from], b = P[q.to];
      const x = a.x + (b.x - a.x) * k, y = a.y + (b.y - a.y) * k;
      ctx.strokeStyle = 'rgba(255,255,255,0.55)'; ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(a.x, a.y); ctx.lineTo(x, y); ctx.stroke();
      ctx.fillStyle = 'rgba(255,255,255,0.14)';
      ctx.beginPath(); ctx.arc(x, y, 6, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = '#FFFFFF';
      ctx.beginPath(); ctx.arc(x, y, 1.8, 0, Math.PI * 2); ctx.fill();
    }
    this.pulses = keep.slice(-160);
    return env;
  }
}
