"use client";

import { useState } from "react";
import { asset } from "@/lib/format";
import { check, loadBaseline, parseLog } from "@/lib/monitor";

const LABELS = {
  qpp_max: "Top-1 score fell",
  ks_top1: "KS test on top-1 scores",
  psi_mean10: "PSI on mean top-10 score",
};

function Strip({ name, values, threshold, alarms, windows }) {
  // a one-sided check (qpp_*) can go far below zero when scores rise; clip that side so the
  // bars near the threshold stay readable. Clipped bars are drawn faded.
  const hi = Math.max(...values, threshold);
  const floor = hi > 0 ? -1.5 * hi : -Infinity;
  const lo = Math.max(Math.min(0, ...values, threshold), floor);
  const span = hi - lo || 1;
  const y = (v) => 6 + ((hi - Math.max(v, lo)) / span) * 52;
  const step = 100 / values.length;
  return (
    <div className="strip">
      <div className="strip__head">
        <span>{LABELS[name] || name} <code>{name}</code></span>
        <span className="muted">{alarms.filter(Boolean).length} of {values.length} above {threshold.toFixed(4)}</span>
      </div>
      <svg viewBox="0 0 100 64" preserveAspectRatio="none" role="img"
        aria-label={`${name}: one bar per window, dashed line at the threshold`}>
        {values.map((v, i) => {
          const [a, b] = [y(v), y(0)].sort((p, q) => p - q);
          return (
            <rect key={i} x={i * step + step * 0.08} width={step * 0.84} y={a} height={Math.max(b - a, 0.6)}
              className={`${alarms[i] ? "is-alarm" : ""} ${v < lo ? "is-clipped" : ""}`}>
              <title>{`window ${i + 1} (queries ${windows[i].start + 1}–${windows[i].end}): ${v.toFixed(4)}${alarms[i] ? ", alarm" : ""}`}</title>
            </rect>
          );
        })}
        <line x1="0" x2="100" y1={y(threshold)} y2={y(threshold)} className="strip__threshold" />
      </svg>
    </div>
  );
}

function Drop({ label, hint, file, onFile }) {
  const [over, setOver] = useState(false);
  const read = (f) => f && f.text().then((t) => onFile({ name: f.name, text: t }));
  return (
    <label className={`drop-file ${over ? "is-over" : ""} ${file ? "is-set" : ""}`}
      onDragOver={(e) => { e.preventDefault(); setOver(true); }}
      onDragLeave={() => setOver(false)}
      onDrop={(e) => { e.preventDefault(); setOver(false); read(e.dataTransfer.files[0]); }}>
      <input type="file" onChange={(e) => read(e.target.files[0])} />
      <span className="drop-file__label">{label}</span>
      <span className="muted small">{file ? file.name : hint}</span>
    </label>
  );
}

export default function LogChecker() {
  const [baseline, setBaseline] = useState(null);
  const [log, setLog] = useState(null);
  const [distances, setDistances] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const run = (b = baseline, l = log, d = distances) => {
    setError(null);
    setResult(null);
    if (!b || !l) return;
    try {
      const m = loadBaseline(b.text);
      const r = check(m, parseLog(l.text, { distances: d, source: l.name }));
      setResult({ m, ...r });
    } catch (e) {
      setError(e.message);
    }
  };

  const sample = async () => {
    const [b, l] = await Promise.all(["baseline.json", "today.jsonl"].map((f) => fetch(asset(`/docs/sample/${f}`)).then((r) => r.text())));
    const bf = { name: "baseline.json (NFCorpus demo)", text: b }, lf = { name: "today.jsonl (NFCorpus demo)", text: l };
    setBaseline(bf);
    setLog(lf);
    setDistances(false);
    run(bf, lf, false);
  };

  const names = result ? Object.keys(result.m.thresholds) : [];
  const readings = {};
  result?.windows.forEach((w, i) => { if (w.alarm) (readings[w.reading] ||= []).push(i + 1); });
  const nAlarm = result ? result.windows.filter((w) => w.alarm).length : 0;

  return (
    <div className="checker">
      <div className="checker__inputs">
        <Drop label="Baseline" hint="baseline.json from silent-rag-monitor fit" file={baseline}
          onFile={(f) => { setBaseline(f); run(f, log, distances); }} />
        <Drop label="Log to check" hint="JSONL, one {&quot;scores&quot;: [...]} per query" file={log}
          onFile={(f) => { setLog(f); run(baseline, f, distances); }} />
      </div>
      <div className="checker__row">
        <label className="check">
          <input type="checkbox" checked={distances} onChange={(e) => { setDistances(e.target.checked); run(baseline, log, e.target.checked); }} />
          Scores are distances (lower = closer)
        </label>
        <button type="button" className="button" onClick={sample}>Load the NFCorpus demo</button>
      </div>
      <p className="muted small">Files stay in this tab: the checks run in your browser, and nothing is uploaded.</p>

      {error && <p className="checker__error" role="alert">{error}</p>}

      {result && (
        <div className="checker__out" aria-live="polite">
          <p className={`checker__status ${nAlarm ? "bad" : "good"}`}>
            {nAlarm ? `${nAlarm} of ${result.windows.length} windows alarmed` : `No alarms in ${result.windows.length} windows`}
          </p>
          <p className="muted small">
            Windows of {result.m.window} queries, thresholds for {Math.round(result.m.falseAlarm * 100)}% false alarms
            {result.m.burnedIn ? `, re-centred on ${result.m.meta.burn_in.windows} burn-in windows` : ""}.
            {result.leftover ? ` The last ${result.leftover} queries don’t fill a window and weren’t checked.` : ""}
          </p>
          {names.map((n) => (
            <Strip key={n} name={n} windows={result.windows} threshold={result.m.thresholds[n]}
              values={result.windows.map((w) => w.scores[n])} alarms={result.windows.map((w) => w.alarms[n])} />
          ))}
          {Object.entries(readings).map(([text, ix]) => (
            <p key={text} className="checker__reading"><b>{ix.length === 1 ? "Window" : "Windows"} {ix.join(", ")}.</b> {text}</p>
          ))}
          <div className="table-wrap">
            <table className="table table--compact table--windows">
              <thead><tr><th>#</th><th>Queries</th>{names.map((n) => <th key={n}>{n}</th>)}<th>Top-1 change</th><th>Alarm</th></tr></thead>
              <tbody>
                {result.windows.map((w, i) => (
                  <tr key={i}>
                    <td className="num">{i + 1}</td>
                    <td className="num">{w.start + 1}–{w.end}{w.firstTime ? <span className="muted small"> {w.firstTime} to {w.lastTime}</span> : null}</td>
                    {names.map((n) => <td key={n} className={`num ${w.alarms[n] ? "bad" : ""}`}>{w.scores[n].toFixed(4)}</td>)}
                    <td className="num">{w.top1Change >= 0 ? "+" : ""}{w.top1Change.toFixed(4)}</td>
                    <td className={w.alarm ? "bad" : "muted"}>{w.alarm ? "alarm" : "–"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
