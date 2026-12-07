"use client";

import { useState } from "react";

// A code block with a copy button. `lang` is only a label.
export default function Code({ children, lang }) {
  const [copied, setCopied] = useState(false);
  const text = String(children).replace(/\n$/, "");
  const copy = async () => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(true);
      setTimeout(() => setCopied(false), 1400);
    } catch { /* clipboard blocked; the text is still selectable */ }
  };
  return (
    <div className="code">
      <div className="code__bar">
        <span>{lang}</span>
        <button type="button" onClick={copy} aria-label="Copy to clipboard">{copied ? "Copied" : "Copy"}</button>
      </div>
      <pre><code>{text}</code></pre>
    </div>
  );
}
