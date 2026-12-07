import Link from "next/link";
import SiteHeader, { SiteFooter, REPO, GUIDE } from "@/components/SiteHeader";
import Code from "@/components/Code";
import LogChecker from "@/components/LogChecker";
import { asset } from "@/lib/format";

export const metadata = {
  title: "Docs: silent-rag-monitor",
  description: "Install silent-rag-monitor, fit a baseline from your retrieval logs, and get alarms when retrieval scores drift. No labels, no model, no API key.",
};

const TOC = [
  ["install", "Install"],
  ["quickstart", "Quick start"],
  ["logs", "Log format"],
  ["try", "Check a log in the browser"],
  ["commands", "Commands"],
  ["python", "Python API"],
  ["checks", "Choosing checks"],
  ["thresholds", "Thresholds and burn-in"],
  ["alarms", "Reading an alarm"],
  ["limits", "Limits"],
];

const FIT_FLAGS = [
  ["--log", "required", "Known-good traffic: JSONL, parquet or CSV, one query per line, in arrival order"],
  ["--out", "required", "Where to write the baseline (JSON)"],
  ["--checks", "qpp_max,ks_top1,psi_mean10", "Comma-separated; silent-rag-monitor checks lists them all"],
  ["--window", "100", "Queries per window. Every threshold is for this size"],
  ["--false-alarm", "0.05", "Share of clean windows allowed to alarm"],
  ["--calibration-windows", "500", "Random windows drawn to set each threshold"],
  ["--seed", "0", "Seeds the split and the calibration windows"],
  ["--distances", "off", "Scores are distances, lower = closer; they are negated"],
];

const CHECK_ROWS = [
  ["qpp_max", "Mean top-1 score fell", "0.91–0.97", "0.02–0.14, backwards", "7–32%"],
  ["ks_top1", "Distribution of top-1 scores changed", "0.60–0.70", "1.00", "7–23%"],
  ["psi_mean10", "Distribution of mean top-10 scores changed", "0.62–0.71", "0.96–1.00", "7–25%"],
];

export default function Docs() {
  return (
    <>
      <SiteHeader home="/" links={[["Project", "/"], ["Replay", "/#replay"], ["Results", "/#results"], ["Docs", "/docs/"]]} />

      <main className="wrap docs">
        <aside className="docs__toc" aria-label="On this page">
          <p className="label">On this page</p>
          <ol>
            {TOC.map(([id, name]) => <li key={id}><a href={`#${id}`}>{name}</a></li>)}
          </ol>
          <p className="label docs__toc-more">More</p>
          <ol>
            <li><a href={GUIDE}>Monitoring guide</a></li>
            <li><a href={asset("/docs/example-report.html")}>Example HTML report</a></li>
            <li><a href="https://pypi.org/project/silent-rag/">PyPI</a></li>
          </ol>
        </aside>

        <article className="prose">
          <header className="docs__head">
            <p className="label">silent-rag 0.3</p>
            <h1>silent-rag-monitor</h1>
            <p className="lead">
              Watches a RAG system’s retrieval scores and alarms when they drift from a known-good week.
              It needs only each query’s top 10 similarity scores: no relevance labels, no model, no
              API key. The checks and their thresholds come from <Link href="/">the benchmark</Link>,
              which tested them on seven datasets.
            </p>
          </header>

          <section id="install">
            <h2>Install</h2>
            <p>The monitor is a command-line tool. pipx keeps it in its own environment and puts it on your PATH:</p>
            <Code lang="shell">pipx install silent-rag</Code>
            <p>
              As a library, install it into your project’s environment
              with <code>pip install silent-rag</code> or <code>uv add silent-rag</code>. It needs
              Python 3.10 or later and pulls in only numpy, pandas, scipy and pyarrow.
            </p>
            <h3>The demo and the benchmark</h3>
            <p>
              <code>silent-rag-monitor demo</code> and the full benchmark embed documents, so they need
              the <code>bench</code> extra (sentence-transformers, faiss, datasets; PyTorch comes with
              them, a few hundred MB):
            </p>
            <Code lang="shell">{`pipx install --python python3.13 "silent-rag[bench]"`}</Code>
            <p className="callout">
              <b>Python 3.15:</b> faiss-cpu has no build for 3.15 yet, so <code>silent-rag[bench]</code> fails
              to install there. Use Python 3.10 to 3.14 for the extra, as above. The plain install
              works on 3.15.
            </p>
          </section>

          <section id="quickstart">
            <h2>Quick start</h2>
            <p>See it work first. The demo builds logs from NFCorpus, breaks part of them on purpose, and prints what the monitor says next to what really happened:</p>
            <Code lang="shell">silent-rag-monitor demo</Code>
            <p>On your own traffic, it is three steps:</p>
            <ol className="steps-list">
              <li><b>Fit</b> a baseline on a week you know was healthy. At least 1,000 queries; more is better.</li>
              <li><b>Burn in</b> (optional, recommended): re-centre the thresholds on the first 10 windows after a verified deploy.</li>
              <li><b>Check</b> new traffic. The exit code is 1 if any window alarms, so it drops into cron or CI.</li>
            </ol>
            <Code lang="shell">{`silent-rag-monitor fit    --log last_week.jsonl --out baseline.json
silent-rag-monitor burnin --log first_hours.jsonl --baseline baseline.json
silent-rag-monitor check  --log today.jsonl --baseline baseline.json --html report.html`}</Code>
            <p>
              <code>check</code> prints a table of windows and what the benchmark saw behind each alarm
              pattern. <code>--html</code> also writes a self-contained page with a chart per check,
              like <a href={asset("/docs/example-report.html")}>this one from the demo</a>.
            </p>
          </section>

          <section id="logs">
            <h2>Log format</h2>
            <p>JSON Lines, one object per query, in the order the queries arrived:</p>
            <Code lang="jsonl">{`{"query_id": "q1", "scores": [0.71, 0.69, 0.66, 0.64, 0.63, 0.61, 0.60, 0.60, 0.58, 0.57]}
{"query_id": "q2", "scores": [0.55, 0.52, 0.52, 0.50, 0.49, 0.47, 0.47, 0.46, 0.45, 0.44], "time": "2026-12-06T09:14:02Z"}`}</Code>
            <ul>
              <li><code>scores</code>: the top-k similarity scores your vector store returned, k ≥ 10, sorted high to low. Only the first 10 are used.</li>
              <li><code>query_id</code> and <code>time</code> are optional. <code>time</code> only labels windows. Other fields are ignored.</li>
              <li>A parquet or CSV file with a <code>scores</code> column works too.</li>
              <li>If your store returns distances (lower = closer), pass <code>--distances</code>.</li>
            </ul>
            <p>Logging this is usually one line where you already call the vector store:</p>
            <Code lang="python">{`hits = index.search(query_vector, k=10)
log.write(json.dumps({"query_id": qid, "scores": [h.score for h in hits]}) + "\\n")`}</Code>
          </section>

          <section id="try">
            <h2>Check a log in the browser</h2>
            <p>
              Drop in a baseline made by <code>fit</code> and a log, and this page runs the same checks
              as <code>silent-rag-monitor check</code>. The port is tested against the Python monitor
              on every change: the same windows, scores to 1e-9 and the same alarms. Or load the demo’s files:
              two clean windows, then a stalled upgrade, skipped normalization and a finished model switch, two windows each.
            </p>
            <LogChecker />
          </section>

          <section id="commands">
            <h2>Commands</h2>
            <h3><code>fit</code></h3>
            <p>
              Splits the known-good log in two at random. One half becomes the reference every check
              compares against. The other half sets the thresholds: each check runs on 500 random
              windows from it, and the threshold is the score that 5% of them exceed.
            </p>
            <div className="table-wrap">
              <table className="table table--compact table--flags">
                <thead><tr><th>Flag</th><th>Default</th><th>What it does</th></tr></thead>
                <tbody>{FIT_FLAGS.map(([f, d, w]) => <tr key={f}><td><code>{f}</code></td><td className="muted">{d}</td><td>{w}</td></tr>)}</tbody>
              </table>
            </div>
            <p>It warns when fewer than 500 queries set the thresholds, since the false-alarm rate can then run well above 5%.</p>

            <h3><code>burnin</code></h3>
            <p>
              Re-centres each threshold on the first windows of live traffic: the threshold becomes the
              median of the check on those windows plus the distance from the median to the threshold
              that <code>fit</code> found. <code>--windows</code> sets how many (default 10, minimum 5),
              and <code>--out</code> writes a new file instead of updating the baseline. Running it again
              starts from the fit thresholds. It warns if most burn-in windows already alarm on a check, the sign the burn-in wasn’t clean; a few alarms among 10 windows are normal. Why and when
              to use it is under <a href="#thresholds">Thresholds and burn-in</a>.
            </p>

            <h3><code>check</code></h3>
            <p>
              Cuts the log into consecutive windows of the baseline’s size and scores each. Queries that
              don’t fill a last window are skipped and reported. Exit code 0 means no alarm, 1 means at
              least one window alarmed, 2 means an error (a bad file, too few queries).
            </p>
            <ul>
              <li><code>--html PATH</code> also writes the HTML report: no scripts, no external files, safe to attach to a ticket.</li>
              <li><code>--json</code> prints every window’s scores, alarms and reading instead of the table.</li>
              <li><code>--distances</code> as for <code>fit</code>.</li>
            </ul>

            <h3><code>checks</code> and <code>demo</code></h3>
            <p>
              <code>checks</code> lists the 17 score checks you can pass to <code>fit --checks</code>.
              <code> demo</code> runs the NFCorpus demo and leaves its logs and baseline in <code>./monitor-demo</code> (<code>--out</code> to change it).
            </p>
          </section>

          <section id="python">
            <h2>Python API</h2>
            <p>
              The same steps without files, for calling from a service. Anything that takes a log also
              takes a list of per-query score lists, or a 2-D array, high to low.
            </p>
            <Code lang="python">{`from silent_rag import Monitor

m = Monitor.fit(good_week_scores)          # list of top-10 score lists
m.burn_in(first_clean_scores)              # optional; returns warnings
m.save("baseline.json")                    # same file the CLI writes

m = Monitor.load("baseline.json")
for w in m.check(today_scores):            # consecutive windows of m.window
    if w.alarm:
        print(w.start, w.end, w.alarms, w.reading())

# or score windows as your service fills them
w = m.check_window(last_100_queries_scores)`}</Code>
            <div className="table-wrap">
              <table className="table table--compact table--flags table--api">
                <thead><tr><th>Name</th><th>What it is</th></tr></thead>
                <tbody>
                  <tr><td><code>Monitor.fit(log, checks, window=100, false_alarm=0.05, calibration_windows=500, seed=0)</code></td><td>Fit on known-good traffic</td></tr>
                  <tr><td><code>m.burn_in(log, windows=10)</code></td><td>Re-centre thresholds in place; returns a list of warnings</td></tr>
                  <tr><td><code>m.check(log)</code></td><td>A <code>WindowResult</code> per full window</td></tr>
                  <tr><td><code>m.check_window(scores)</code></td><td>One <code>WindowResult</code> for exactly <code>m.window</code> queries</td></tr>
                  <tr><td><code>m.save(path)</code>, <code>Monitor.load(path)</code></td><td>The baseline file the CLI reads and writes</td></tr>
                  <tr><td><code>m.thresholds</code>, <code>m.burned_in</code></td><td>Current thresholds; whether a burn-in was applied</td></tr>
                  <tr><td><code>WindowResult</code></td><td><code>start</code>, <code>end</code>, <code>first_time</code>, <code>last_time</code>, <code>scores</code>, <code>alarms</code>, <code>alarm</code>, <code>top1_change</code>, <code>reading()</code>, <code>to_dict()</code></td></tr>
                  <tr><td><code>read_log(path, distances=False)</code>, <code>make_log(scores, distances=…)</code></td><td>Read a file, or validate scores; use <code>make_log(…, distances=True)</code> for distances</td></tr>
                  <tr><td><code>silent_rag.monitor.html_report(m, results, leftover)</code></td><td>The HTML report as a string</td></tr>
                </tbody>
              </table>
            </div>
          </section>

          <section id="checks">
            <h2>Choosing checks</h2>
            <p>
              The three defaults were picked from the benchmark’s held-out results, on six datasets the
              checks were never tuned on. AUROC: how well a check separates damaged windows from
              healthy ones; 0.5 is chance, below 0.5 it points the wrong way.
            </p>
            <div className="table-wrap">
              <table className="table table--compact table--flags">
                <thead><tr><th>Check</th><th>Alarms when</th><th>Stalled model upgrade</th><th>Index built without normalization</th><th>Clean false alarms</th></tr></thead>
                <tbody>{CHECK_ROWS.map(([c, w, f1, f5, fa]) => (
                  <tr key={c}><td><code>{c}</code></td><td>{w}</td><td className="num">{f1}</td><td className="num">{f5}</td><td className="num">{fa}</td></tr>
                ))}</tbody>
              </table>
            </div>
            <p>
              <code>qpp_max</code> is the best single check for a half-finished embedding upgrade, but it only
              alarms when scores fall. Documents indexed without normalization raise scores, and there it
              points the wrong way, which is why the defaults pair it with KS and PSI. The last column is
              the clean false-alarm rate with thresholds from other deployments, the range over datasets;
              it was meant to be 5%. The other 14 checks are there for experiments. The{" "}
              <a href={GUIDE}>monitoring guide</a> has the full tables.
            </p>
          </section>

          <section id="thresholds">
            <h2>Thresholds and burn-in</h2>
            <p>
              A threshold set for 5% false alarms is 5% on the traffic it was fit on. Live traffic sits
              at a slightly different level, so the real rate drifts. In the benchmark, thresholds
              averaged about 5% across deployments but reached 45–80% on the worst one for some checks.
            </p>
            <p>
              Burn-in fixes most of that. Each deployment scores its first 10 clean windows and shifts
              every threshold to its own level. On NFCorpus this cut the worst deployment’s false alarms
              from 13–80% to 10–23% across the score checks, kept the average near 5%, and caught up to
              11 points more of the stalled upgrade. 10 windows did as well as 20; 5 was noticeably worse.
            </p>
            <p className="callout">
              <b>The burn-in has to be clean.</b> A failure already under way during those windows raises
              the level and hides itself. Run it right after a deploy you have checked, and confirm it
              with a relevance check. <code>burnin</code> warns if most burn-in windows already alarm on a check.
            </p>
            <p>
              Refit after any intended change to the model, the index, k or the window size. A threshold
              from one setup means nothing in another.
            </p>
          </section>

          <section id="alarms">
            <h2>Reading an alarm</h2>
            <p>
              An alarm means the scores look different from the baseline, not that answers got worse.
              Each alarm comes with what the benchmark saw behind that pattern:
            </p>
            <ul>
              <li><b>Top scores fell:</b> a partial embedding upgrade or a chunking change. Also a shift in what users ask, or an intended switch to a model whose scores sit lower.</li>
              <li><b>Scores rose:</b> documents indexed without normalization, which outrank everything. Also an intended switch to a model whose scores sit higher.</li>
              <li><b>The distribution changed:</b> model changes, including a finished switch, and shifts in what users ask.</li>
            </ul>
            <p>Treat an alarm as the trigger for a check, not the verdict: read a sample of the window’s queries and results, or run a relevance judge on them.</p>
          </section>

          <section id="limits">
            <h2>Limits</h2>
            <ul>
              <li>It sees scores, so it misses damage that changes which documents come back without changing their scores. Off-topic documents added to the index did that in the benchmark: no score check saw them.</li>
              <li>The evidence is from injected failures on public English datasets with one retriever model and 100-query windows. Your traffic can behave differently.</li>
              <li>Burn-in was tested on NFCorpus only, after the held-out run.</li>
              <li>Repeated questions in traffic break the assumptions behind the thresholds.</li>
            </ul>
            <p>
              Issues and questions: <a href={`${REPO}/issues`}>GitHub</a>. The method, the failures and
              every number behind this page are in the <a href={GUIDE}>monitoring guide</a> and
              the <a href={REPO}>repository</a>.
            </p>
          </section>
        </article>
      </main>

      <SiteFooter />
    </>
  );
}
