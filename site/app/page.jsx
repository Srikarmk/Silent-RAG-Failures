import summary from "@/data/summary.json";
import heldout from "@/data/heldout.json";
import Monitor from "@/components/Monitor";
import Replay from "@/components/Replay";
import IndexMap from "@/components/IndexMap";
import QueryExplorer from "@/components/QueryExplorer";
import Reveal from "@/components/Reveal";

const REPO = "https://github.com/Srikarmk/Silent-RAG-Failures";
const GUIDE = `${REPO}/blob/main/docs/monitoring_guide.md`;

const steps = [
  {
    title: "Sample a window",
    text: "100 test questions, scored against a separate clean reference window of 100.",
    rows: [["Questions", "100"], ["Reference", "separate 100"]],
    tag: ["sampled", ""],
  },
  {
    title: "Break the index",
    text: "Inject one failure at a set severity, here a stalled upgrade at 30% of the index.",
    rows: [["Failure", "F1, 30%"], ["Rows changed", "1,090 of 3,633"]],
    tag: ["damaged", "warn"],
  },
  {
    title: "Score from logs",
    text: "Checks see questions, top-10 results and the index. Never relevance labels.",
    rows: [["Re-embed", "58 / 200 off"], ["Top-1 mean", "0.505"]],
    tag: ["scored", "warn"],
  },
  {
    title: "Grade with labels",
    text: "A paired bootstrap on nDCG@10 decides whether the damage was real.",
    rows: [["nDCG@10 drop", "0.032"], ["p-value", "0.001"]],
    tag: ["harmful", "bad"],
  },
];

const failures = [
  ["F1", "Partial embedding upgrade", "a re-embedding job stops partway, so the index mixes two models"],
  ["F2", "Off-topic and stale documents", "unrelated passages loaded, or old versions left beside their updates"],
  ["F3", "Chunking change", "long documents re-indexed as chunks (MLDR)"],
  ["F4", "Questions outside the corpus", "not tested: there is no ground truth for them"],
  ["F5", "Configuration mismatch", "new documents arrive through a pipeline that skips normalization"],
];

const harmless = [
  ["Finished model upgrade", "documents and questions both move to a new model; retrieval improves"],
  ["Mixed truncation", "some documents re-embedded at 512 tokens instead of 256"],
  ["Topic shift", "users ask about different topics; the index is unchanged"],
  ["Questions without normalization", "scores rescale, ranking stays the same"],
];

const checks = [
  ["qpp_max", "Top score fell", "Drop in the mean top-1 similarity score"],
  ["ks_top1", "KS test", "Two-sample test on top-1 scores against the reference"],
  ["psi_mean10", "PSI", "Population stability on the mean of the top 10 scores"],
  ["combined_scores", "Combined score checks", "Logistic regression over 11 score checks, fit on NFCorpus"],
  ["canary", "Canary queries", "100 fixed questions; how much their top 10 changed"],
  ["re_embed", "Re-embedding check", "Re-encodes 200 stored documents and compares the vectors"],
  ["domain_classifier_retrieved_docs", "Retrieved-docs classifier", "Tells this window’s retrieved documents from the reference’s"],
];

const advice = [
  ["Watch the top retrieval score all the time.", "It is free, and caught a half-finished upgrade to bge-small with AUROC 0.91–0.96 on six datasets it was never tuned on."],
  ["Pair it with a KS or PSI test on the same scores.", "The top score only alarms when scores fall. KS caught every harmful window of an index built partly without normalization."],
  ["Re-embed a sample after every re-indexing job.", "It catches a stalled upgrade from 10% of the index, and fires on every model change, good or bad."],
  ["Treat an alarm as “something changed”.", "Confirm with a relevance check. An LLM judge behind the cheap checks cut false alarms from 13% to 5% on NFCorpus."],
  ["Calibrate on each deployment.", "Fit the reference on 200 questions and shift the threshold over 10 clean windows; one pooled threshold gave 0–75% false alarms."],
  ["Clean up the index itself.", "No score check saw off-topic documents, and stale copies beside their updates did six times the damage."],
];

const costs = [
  ["Score checks (QPP, PSI, KS)", "0.2–1 ms"],
  ["Combined score checks", "4.5–6 ms"],
  ["Canary queries", "8–145 ms"],
  ["Re-embedding, 200 docs", "2–3 s"],
  ["LLM judge, 100 × 5 (local model)", "~5 min uncached"],
];

const EXTRA = [["arguana", "ArguAna"], ["scidocs", "SciDocs"], ["cqadupstack_android", "Android"], ["cqadupstack_programmers", "Programmers"]];
const tone = (x) => (x === null ? "" : x >= 0.8 ? "good" : x < 0.4 ? "bad" : "");
const swapHarm = (d) => heldout.datasets[d].harm.find((r) => r.failure === "H_full_swap_bge").harmful;
const ds2 = (det, f) => ["scifact", "fiqa"].map((d) => heldout.datasets[d].auroc[det][f]);
const alarms2 = (det, c) => ["scifact", "fiqa"].map((d) => heldout.datasets[d].alarms[det][c]);
const two = (xs, fmt) => xs.map(fmt).join(" / ");
const auc = (x) => (x === null ? "–" : x.toFixed(2));
const pc = (x) => `${Math.round(x * 100)}%`;
const strong = (xs) => Math.min(...xs) >= 0.8;
const backwards = (xs) => Math.max(...xs) < 0.4;

export default function Page() {
  return (
    <>
      <header className="bar">
        <div className="wrap bar__inner">
          <a className="wordmark" href="#top">Silent Failures</a>
          <nav aria-label="Sections">
            <a href="#replay">Replay</a>
            <a href="#failures">Failures</a>
            <a href="#results">Results</a>
            <a href="#guide">Guide</a>
            <a href="#run">Run it</a>
            <a className="bar__cta" href={REPO}>GitHub</a>
          </nav>
        </div>
      </header>

      <main id="top" className="wrap">
        <section className="hero" aria-labelledby="hero-title">
          <h1 id="hero-title">No errors. Worse answers.</h1>
          <p className="lead">
            Silent Failures is a benchmark that breaks RAG retrieval on purpose, then tests which
            label-free signals notice before users do. Tuned on NFCorpus, tested on six datasets it never saw.
          </p>
          <Monitor levels={summary.levels} examples={summary.examples.slice(0, 3)} />
          <p className="note">
            Real NFCorpus numbers from the benchmark’s F1 injector: part of the index re-embedded
            with all-MiniLM-L6-v2 while questions stay on multi-qa-MiniLM-L6-cos-v1.
          </p>
        </section>

        <Reveal as="section" className="section" id="replay" aria-labelledby="replay-title">
          <h2 id="replay-title">Watch a monitor through a failure</h2>
          <p className="section__lead">
            A replay of the frozen held-out runs. Each bar is one window of 100 questions from a
            deployment, first 20 clean, then 20 after something changes. Pick a failure or a
            harmless change, press play, and see which checks fire and whether the damage was real.
          </p>
          <Replay />
        </Reveal>

        <Reveal as="section" className="section" id="how" aria-labelledby="how-title">
          <h2 id="how-title">How a check runs</h2>
          <div className="steps">
            {steps.map((s) => (
              <div className="step" key={s.title}>
                <div className="ticket" data-ui>
                  <div className="ticket__head">
                    <span>Window 7</span>
                    <span className={`tag ${s.tag[1] && `tag--${s.tag[1]}`}`}>{s.tag[0]}</span>
                  </div>
                  <dl>
                    {s.rows.map(([k, v]) => (
                      <div key={k}><dt>{k}</dt><dd>{v}</dd></div>
                    ))}
                  </dl>
                </div>
                <h3>{s.title}</h3>
                <p>{s.text}</p>
              </div>
            ))}
          </div>
        </Reveal>

        <Reveal as="section" className="section split" aria-labelledby="map-title">
          <div className="split__text">
            <h2 id="map-title">Same text, new vectors</h2>
            <p>
              Each line is one NFCorpus document, from where the index model put it to where
              all-MiniLM-L6-v2 puts the same text. Both models output 384 dimensions, so nothing
              complains when they are mixed, yet a document’s two vectors share a cosine of only{" "}
              <strong>{summary.map_cos.toFixed(2)}</strong> on average.
            </p>
            <p className="note">All 3,633 documents on the clean index’s first two principal components; lines show 260 of them.</p>
          </div>
          <IndexMap />
        </Reveal>

        <Reveal as="section" className="section" id="failures" aria-labelledby="failures-title">
          <h2 id="failures-title">Failures, and changes that aren’t</h2>
          <p className="section__lead">
            Each failure runs at 10% to 90% of the index or traffic. Each has a harmless twin that
            moves the same numbers without hurting retrieval, so a check that fires on both is
            measuring change, not damage.
          </p>
          <div className="cols">
            <ul className="list">
              {failures.map(([id, name, how]) => (
                <li key={id}>
                  <span className="list__id">{id}</span>
                  <span><span className="list__name">{name}</span>, {how}</span>
                </li>
              ))}
            </ul>
            <div className="facts">
              <div>
                <h3>Harmless changes</h3>
                <ul className="plain">
                  {harmless.map(([name, how]) => <li key={name}><span className="list__name">{name}</span>: {how}</li>)}
                </ul>
              </div>
              <div>
                <h3>Datasets</h3>
                <p>NFCorpus (3,633 medical abstracts) for all tuning. SciFact (5,183 abstracts) and FiQA (57,638 forum posts) were held out until one frozen run. Four more domains came later, each in its own frozen run: ArguAna debate arguments, SciDocs papers, and the Android and Programmers forums of CQADupStack.</p>
              </div>
              <div>
                <h3>What counts as harm</h3>
                <p>A window is harmful when its nDCG@10 drop is at least 0.02 and significant under a one-sided paired bootstrap at α = 0.05. Checks never see this label.</p>
              </div>
            </div>
          </div>
        </Reveal>

        <Reveal as="section" className="section" id="results" aria-labelledby="results-title">
          <h2 id="results-title">Which check catches which failure</h2>
          <p className="section__lead">
            Held-out results, SciFact / FiQA: {heldout.seeds} deployments × {heldout.trials} windows of{" "}
            {heldout.window} questions per condition. AUROC separates harmful windows from clean
            and harmless ones; 0.5 is chance, and below 0.5 the check points the wrong way.
          </p>
          <div className="table-wrap">
            <table className="table table--results">
              <thead>
                <tr>
                  <th scope="col">Check</th>
                  <th scope="col">Stalled upgrade, bge-small</th>
                  <th scope="col">Stalled upgrade, all-MiniLM</th>
                  <th scope="col">Normalization skipped</th>
                  <th scope="col">Alarms on a finished upgrade to bge-small</th>
                  <th scope="col">Clean false alarms</th>
                </tr>
              </thead>
              <tbody>
                {checks.map(([id, name, how]) => {
                  const cells = ["F1_partial_upgrade_bge", "F1_partial_upgrade_minilm", "F5_index_no_normalize"].map((f) => ds2(id, f));
                  return (
                    <tr key={id}>
                      <td><span className="table__name">{name}</span><span className="muted small table__how">{how}</span></td>
                      {cells.map((xs, i) => (
                        <td key={i} className={`num ${strong(xs) ? "good" : backwards(xs) ? "bad" : ""}`}>{two(xs, auc)}</td>
                      ))}
                      <td className="num">{two(alarms2(id, "H_full_swap_bge"), pc)}</td>
                      <td className="num muted">{two(alarms2(id, "clean"), pc)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
          <p className="note">
            Green: AUROC of 0.80 or more on both datasets. Red: below 0.40 on both, so the check
            moves the wrong way. Alarm thresholds are each deployment’s 95th percentile of the other
            deployments’ clean windows. Off-topic documents did no measurable harm on either held-out
            set, so they have no column. From <code>results/final.parquet</code>, run{" "}
            <code>{heldout.runs.scifact}</code>.
          </p>

          <h3 className="subhead">Four more domains</h3>
          <p className="section__lead">
            The same checks on debate arguments, scientific papers and two technical Q&amp;A forums,
            each frozen and run once. Each cell is AUROC for the stalled bge-small upgrade, then for
            skipped normalization.
          </p>
          <div className="table-wrap">
            <table className="table table--results">
              <thead>
                <tr>
                  <th scope="col">Check</th>
                  {EXTRA.map(([d, name]) => <th key={d} scope="col">{name}</th>)}
                </tr>
              </thead>
              <tbody>
                {checks.map(([id, name]) => (
                  <tr key={id}>
                    <td><span className="table__name">{name}</span></td>
                    {EXTRA.map(([d]) => {
                      const a = heldout.datasets[d].auroc[id];
                      const [f1, f5] = [a.F1_partial_upgrade_bge, a.F5_index_no_normalize];
                      return (
                        <td key={d} className="num">
                          <span className={tone(f1)}>{auc(f1)}</span> / <span className={tone(f5)}>{auc(f5)}</span>
                        </td>
                      );
                    })}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="note">
            The pattern held: the top score caught the stalled upgrade and pointed the wrong way on
            skipped normalization, and KS caught the reverse. Two things did not hold. The finished
            upgrade to bge-small, harmless everywhere else, made both forums worse (harmful in{" "}
            {pc(swapHarm("cqadupstack_android"))} of Android windows and {pc(swapHarm("cqadupstack_programmers"))} of
            Programmers windows). And on SciDocs the top-score check raised false alarms on{" "}
            {pc(heldout.datasets.scidocs.alarms.qpp_max.clean)} of clean windows, against{" "}
            {pc(heldout.datasets.arguana.alarms.qpp_max.clean)}–{pc(heldout.datasets.cqadupstack_android.alarms.qpp_max.clean)} on
            the other three. These sets have no training split, so canaries come from 200 test questions set aside and never scored.
          </p>
        </Reveal>

        <Reveal as="section" className="section split" id="guide" aria-labelledby="guide-title">
          <div className="split__text">
            <h2 id="guide-title">What to run</h2>
            <p>
              The short version of the <a href={GUIDE}>monitoring guide</a>. No single check covers
              every failure, and the ones that compare vectors fire on every model change, so pair
              a cheap score check with a confirmation step.
            </p>
            <table className="table table--compact">
              <caption>Median time per check, one window of 100 questions, laptop CPU</caption>
              <tbody>
                {costs.map(([name, t]) => <tr key={name}><td>{name}</td><td className="num">{t}</td></tr>)}
              </tbody>
            </table>
          </div>
          <ol className="advice">
            {advice.map(([head, body], i) => (
              <li key={head}>
                <span className="list__id num">{i + 1}</span>
                <span><span className="list__name">{head}</span> {body}</span>
              </li>
            ))}
          </ol>
        </Reveal>

        <Reveal as="section" className="section" aria-labelledby="try-title">
          <h2 id="try-title">Try a query</h2>
          <p className="section__lead">Type any NFCorpus test question to compare its top results on the clean index and with half the index upgraded.</p>
          <QueryExplorer />
        </Reveal>

        <Reveal as="section" className="section split" id="run" aria-labelledby="run-title">
          <div className="split__text">
            <h2 id="run-title">Run it on your own logs</h2>
            <p>
              <code>silent-rag-monitor</code> runs the cheap checks on a team’s own retrieval logs.
              It needs no labels, no model and no API key, only each query’s top 10 similarity
              scores. The demo builds logs from NFCorpus, breaks part of them, and prints what the
              monitor says next to what really happened.
            </p>
            <p>
              The full benchmark reproduces from a fresh clone on Linux, macOS and Windows, checked
              on every change by CI. <a href={`${REPO}#running-it`}>Setup and screenshots</a>.
            </p>
          </div>
          <pre className="terminal" data-ui><code>{`pip install "silent-rag[bench] @ git+${REPO}.git"
silent-rag-monitor demo

# on your own logs: one JSON line per query with its top-10 scores
silent-rag-monitor fit   --log last_week.jsonl --out baseline.json
silent-rag-monitor check --log today.jsonl --baseline baseline.json`}</code></pre>
        </Reveal>
      </main>

      <footer className="footer">
        <div className="wrap footer__inner">
          <div>
            <p className="wordmark">Silent Failures</p>
            <p className="muted">DS5500 Capstone, Northeastern University, Fall 2026</p>
          </div>
          <p className="muted">Srikar Manda, Alekhya Bulusu, Shane Hussey, Ying-Jen Chiang</p>
          <p>
            <a href={REPO}>Code</a>
            <a href={GUIDE}>Guide</a>
            <a href={`${REPO}/issues`}>Issues</a>
          </p>
        </div>
      </footer>
    </>
  );
}
