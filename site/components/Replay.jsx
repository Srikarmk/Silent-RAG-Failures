"use client";

import { useEffect, useMemo, useRef, useState } from "react";
import { asset } from "@/lib/format";

// Replays real windows from the frozen held-out runs (#29 and the extra domains): one
// deployment's 20 clean windows, then 20 windows after something changes. Every score,
// threshold and nDCG@10 drop is the run's own; nothing here is simulated in the browser.

const BEFORE = 20;
const DATASETS = [["scifact", "SciFact"], ["fiqa", "FiQA"], ["scidocs", "SciDocs"], ["arguana", "ArguAna"],
  ["cqadupstack_android", "Android Q&A"], ["cqadupstack_programmers", "Programmers Q&A"]];
const DETECTORS = {
  qpp_max: "Top score fell (qpp_max)",
  ks_top1: "KS test on top scores",
  psi_mean10: "PSI on mean of top 10",
  re_embed: "Re-embedding check",
  canary: "Canary queries",
};
const EVENTS = [
  { id: "F1_partial_upgrade_bge", name: "Embedding upgrade stalls partway", detail: "part of the index re-embedded with bge-small; questions stay on the old model", harmful: true, sev: "0.5" },
  { id: "F5_index_no_normalize", name: "New documents skip normalization", detail: "part of the index built without the model’s normalization step", harmful: true, sev: "0.1" },
  { id: "F1_partial_upgrade_minilm", name: "Upgrade stalls, similar model", detail: "part of the index re-embedded with all-MiniLM, a close relative", harmful: true, sev: "0.5" },
  { id: "F2_distractors", name: "Off-topic documents loaded", detail: "unrelated documents from another collection added (ArguAna debate arguments; NFCorpus abstracts on ArguAna)", harmful: true, sev: "0.15" },
  { id: "H_full_swap_bge", name: "Finished model upgrade", detail: "documents and questions both moved to bge-small; retrieval improves, except on the two Q&A forums, where it got worse", harmful: false, sev: "1" },
  { id: "H_query_topic_shift", name: "Users ask about new topics", detail: "traffic moves to one topic cluster; the index is unchanged", harmful: false, sev: "0.9" },
  { id: "H_mixed_truncation_512", name: "Some documents re-embedded longer", detail: "part of the index re-embedded at 512 tokens instead of 256", harmful: false, sev: "0.5" },
];
const pctLabel = (s) => `${Math.round(Number(s) * 100)}%`;

function Track({ values, threshold, harmful, shown, label, onHover, hover }) {
  const finite = values.filter((v) => v !== null);
  const lo = Math.min(...finite, threshold), hi = Math.max(...finite, threshold);
  const span = hi - lo || 1;
  const y = (v) => 34 - ((v - lo) / span) * 30;
  const n = values.length;
  let caught = 0, harmfulSeen = 0, falseAlarms = 0, quietSeen = 0;
  values.slice(0, shown).forEach((v, i) => {
    const alarm = v > threshold;
    if (harmful[i]) { harmfulSeen++; if (alarm) caught++; }
    else { quietSeen++; if (alarm) falseAlarms++; }
  });
  return (
    <div className="track">
      <span className="track__name">{label}</span>
      <svg viewBox={`0 0 ${n * 10} 38`} preserveAspectRatio="none" className="track__plot" aria-hidden="true">
        <line x1="0" x2={n * 10} y1={y(threshold)} y2={y(threshold)} className="track__line" />
        <line x1={BEFORE * 10} x2={BEFORE * 10} y1="0" y2="38" className="track__event" />
        {values.map((v, i) => {
          if (i >= shown || v === null) return null;
          const alarm = v > threshold;
          const cls = alarm ? (harmful[i] ? "is-caught" : "is-false") : "";
          return (
            <rect key={i} x={i * 10 + 2} width="6" y={Math.min(y(v), 34) - 1} height={Math.max(36 - Math.min(y(v), 34), 2)}
              className={`track__bar ${cls} ${hover === i ? "is-hover" : ""}`} onMouseEnter={() => onHover(i)} />
          );
        })}
      </svg>
      <span className="track__tally num">
        {harmfulSeen > 0 && <><b className={caught ? "bad" : ""}>{caught}</b>/{harmfulSeen} caught</>}
        {harmfulSeen > 0 && quietSeen > 0 && " · "}
        {quietSeen > 0 && <><b className={falseAlarms ? "warn" : ""}>{falseAlarms}</b>/{quietSeen} false</>}
      </span>
    </div>
  );
}

export default function Replay() {
  const [data, setData] = useState(null);
  const [ds, setDs] = useState("scifact");
  const [seed, setSeed] = useState("0");
  const [event, setEvent] = useState(EVENTS[0].id);
  const [sev, setSev] = useState(EVENTS[0].sev);
  const [shown, setShown] = useState(BEFORE);
  const [playing, setPlaying] = useState(false);
  const [hover, setHover] = useState(null);
  const timer = useRef(null);

  useEffect(() => {
    fetch(asset("/data/replay.json")).then((r) => r.json()).then(setData).catch(() => setData(false));
  }, []);

  const ev = EVENTS.find((e) => e.id === event);
  const severities = useMemo(() => {
    if (!data) return [];
    return Object.keys(data.datasets[ds].conditions)
      .filter((k) => k.startsWith(`${event}@`)).map((k) => k.split("@")[1])
      .sort((a, b) => Number(a) - Number(b));
  }, [data, ds, event]);
  const sevNow = severities.includes(sev) ? sev : severities[0];

  useEffect(() => {
    if (!playing) return;
    timer.current = setInterval(() => {
      setShown((s) => {
        if (s >= 2 * BEFORE) { setPlaying(false); return s; }
        return s + 1;
      });
    }, 260);
    return () => clearInterval(timer.current);
  }, [playing]);

  const pick = (fn) => { fn(); setShown(BEFORE); setPlaying(false); setHover(null); };

  if (data === false) return <p className="note">The replay data didn’t load.</p>;
  if (!data) return <div className="replay replay--loading" data-ui><p className="muted">Loading the held-out windows…</p></div>;

  const D = data.datasets[ds];
  const clean = D.conditions.clean[seed];
  const after = D.conditions[`${event}@${sevNow}`]?.[seed];
  if (!after) return null;
  const join = (k) => [...clean[k], ...after[k]];
  const drop = join("drop");
  const harmful = join("harmful");
  const scores = Object.fromEntries(data.detectors.map((d) => [d, [...clean.scores[d], ...after.scores[d]]]));
  const harmfulAfter = after.harmful.filter(Boolean).length;
  const meanDrop = after.drop.reduce((a, b) => a + b, 0) / after.drop.length;
  const dropHi = Math.max(0.05, ...drop.map(Math.abs));
  const h = hover ?? Math.min(shown, 2 * BEFORE) - 1;

  return (
    <div className="replay" data-ui>
      <div className="replay__controls">
        <div className="replay__group">
          <span className="label">What changes after window 20</span>
          <div className="tabs" role="tablist" aria-label="Event">
            {EVENTS.map((e) => (
              <button key={e.id} type="button" role="tab" aria-selected={e.id === event}
                className={e.harmful ? "" : "is-harmless"}
                onClick={() => pick(() => { setEvent(e.id); setSev(e.sev); })}>
                {e.name}
              </button>
            ))}
          </div>
        </div>
        <div className="replay__row">
          <div className="replay__group">
            <span className="label">Share affected</span>
            <div className="tabs" role="tablist" aria-label="Severity">
              {severities.map((s) => (
                <button key={s} type="button" role="tab" aria-selected={s === sevNow} onClick={() => pick(() => setSev(s))}>{pctLabel(s)}</button>
              ))}
            </div>
          </div>
          <div className="replay__group">
            <span className="label">Held-out dataset</span>
            <div className="tabs" role="tablist" aria-label="Dataset">
              {DATASETS.filter(([id]) => data.datasets[id]).map(([id, name]) => (
                <button key={id} type="button" role="tab" aria-selected={id === ds} onClick={() => pick(() => setDs(id))}>{name}</button>
              ))}
            </div>
          </div>
          <div className="replay__group">
            <span className="label">Deployment</span>
            <div className="tabs" role="tablist" aria-label="Deployment">
              {["0", "1", "2"].map((s) => (
                <button key={s} type="button" role="tab" aria-selected={s === seed} onClick={() => pick(() => setSeed(s))}>{Number(s) + 1}</button>
              ))}
            </div>
          </div>
        </div>
      </div>

      <p className="replay__event">
        <span className={`tag ${ev.harmful ? "tag--bad" : ""}`}>{ev.harmful ? "failure" : "harmless change"}</span>{" "}
        {ev.detail[0].toUpperCase() + ev.detail.slice(1)}. Over its 20 windows nDCG@10 {meanDrop >= 0 ? "drops" : "rises"} by <b className="num">{Math.abs(meanDrop).toFixed(3)}</b> on average, and{" "}
        <b className="num">{harmfulAfter}</b> of 20 are harmful.
      </p>

      <div className="replay__tracks" onMouseLeave={() => setHover(null)}>
        <div className="track track--axis">
          <span />
          <div className="track__axis"><span>clean windows</span><span>after the change</span></div>
          <span />
        </div>
        {data.detectors.map((d) => (
          <Track key={d} label={DETECTORS[d]} values={scores[d]} threshold={D.thresholds[d][seed]}
            harmful={harmful} shown={shown} onHover={setHover} hover={hover} />
        ))}
        <div className="track track--truth">
          <span className="track__name">nDCG@10 drop <span className="muted">(needs labels)</span></span>
          <svg viewBox={`0 0 ${drop.length * 10} 38`} preserveAspectRatio="none" className="track__plot" aria-hidden="true">
            <line x1="0" x2={drop.length * 10} y1="19" y2="19" className="track__line track__line--zero" />
            <line x1={BEFORE * 10} x2={BEFORE * 10} y1="0" y2="38" className="track__event" />
            {drop.map((v, i) => {
              if (i >= shown) return null;
              const hgt = (Math.abs(v) / dropHi) * 17;
              return <rect key={i} x={i * 10 + 2} width="6" y={v >= 0 ? 19 : 19 - hgt} height={Math.max(hgt, 1)}
                className={`track__bar ${harmful[i] ? "is-caught" : "is-truth"} ${hover === i ? "is-hover" : ""}`} onMouseEnter={() => setHover(i)} />;
            })}
          </svg>
          <span className="track__tally num">{h >= 0 && <>window {h + 1}: <b>{drop[h] >= 0 ? "" : "+"}{Math.abs(drop[h]).toFixed(3)}</b>{drop[h] < 0 && " better"}</>}</span>
        </div>
      </div>

      <div className="replay__foot">
        <button type="button" className="button" onClick={() => {
          if (shown >= 2 * BEFORE) setShown(BEFORE);
          setPlaying((p) => !p);
        }}>
          {playing ? "Pause" : shown >= 2 * BEFORE ? "Replay" : shown > BEFORE ? "Resume" : "Play the change"}
        </button>
        <button type="button" className="button button--quiet" onClick={() => { setPlaying(false); setShown(2 * BEFORE); }}>Show all 40</button>
        <p className="legend small muted">
          <i className="sw sw--caught" /> alarm on a harmful window <i className="sw sw--false" /> alarm on a harmless one <i className="sw" /> quiet.
          Dashed line: this deployment’s threshold, set on the other two deployments’ clean windows for 5% false alarms.
        </p>
      </div>
    </div>
  );
}
