import Link from "next/link";

export const REPO = "https://github.com/Srikarmk/Silent-RAG-Failures";
export const GUIDE = `${REPO}/blob/main/docs/monitoring_guide.md`;

// `links` are [label, href]; hrefs starting with "/" go through next/link so the base path applies
export default function SiteHeader({ links, home = "#top" }) {
  return (
    <header className="bar">
      <div className="wrap bar__inner">
        <Link className="wordmark" href={home}>Silent Failures</Link>
        <nav aria-label="Sections">
          {links.map(([label, href]) => (href.startsWith("/")
            ? <Link key={label} href={href}>{label}</Link>
            : <a key={label} href={href}>{label}</a>))}
          <a className="bar__cta" href={REPO}>GitHub</a>
        </nav>
      </div>
    </header>
  );
}

export function SiteFooter() {
  return (
    <footer className="footer">
      <div className="wrap footer__inner">
        <div>
          <p className="wordmark">Silent Failures</p>
          <p className="muted">DS5500 Capstone, Northeastern University, Fall 2026</p>
        </div>
        <p className="muted">Srikar Manda, Alekhya Bulusu, Shane Hussey, Ying-Jen Chiang</p>
        <p>
          <a href={REPO}>Code</a>
          <Link href="/docs/">Docs</Link>
          <a href={GUIDE}>Guide</a>
          <a href="https://pypi.org/project/silent-rag/">PyPI</a>
        </p>
      </div>
    </footer>
  );
}
