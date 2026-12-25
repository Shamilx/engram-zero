import React from "react";

type PrintLang = "python" | "bash" | "json";

function highlightGraphiteLine(line: string, lang: PrintLang): React.ReactNode {
  const trimmed = line.trim();
  if ((lang === "bash" || lang === "python") && trimmed.startsWith("#")) {
    return <span className="text-graphite-muted">{line}</span>;
  }

  let codePart = line;
  let commentPart = "";
  if (lang === "python") {
    const idx = line.indexOf("  #");
    if (idx !== -1) {
      codePart = line.slice(0, idx);
      commentPart = line.slice(idx);
    }
  }

  const regex =
    lang === "json"
      ? /("[^"]*"\s*:|"[^"]*"|\b(?:true|false|null)\b|\b\d+(?:\.\d+)?\b)/g
      : lang === "python"
      ? /("[^"]*"|'[^']*'|\b(?:from|import|print|for|in|True|False|None|return|def|class)\b|\b\d+(?:\.\d+)?\b)/g
      : /("[^"]*"|'[^']*'|--[a-zA-Z0-9-]+|\b(?:pip|install|engram|serve|keygen|keys|revoke|inspect|migrate|bench|stress|curl|export)\b)/g;

  const parts = codePart.split(regex);

  return (
    <>
      {parts.map((tok, i) => {
        if (!tok) return null;
        if (lang === "json") {
          if (/^"[^"]*"\s*:$/.test(tok)) {
            return (
              <span key={i} className="text-accent-2">
                {tok}
              </span>
            );
          }
          return (
            <span key={i} className="text-graphite-ink">
              {tok}
            </span>
          );
        }

        if (/^["']/.test(tok)) {
          return (
            <span key={i} className="text-accent-2">
              {tok}
            </span>
          );
        }

        if (lang === "bash" && tok.startsWith("--")) {
          return (
            <span key={i} className="text-accent-2">
              {tok}
            </span>
          );
        }

        if (
          (lang === "python" &&
            /^(from|import|print|for|in|True|False|None|return|def|class)$/.test(tok)) ||
          (lang === "bash" &&
            /^(pip|install|engram|serve|keygen|keys|revoke|inspect|migrate|bench|stress|curl|export)$/.test(
              tok
            ))
        ) {
          return (
            <span key={i} className="font-medium text-paper">
              {tok}
            </span>
          );
        }

        return (
          <span key={i} className="text-graphite-ink">
            {tok}
          </span>
        );
      })}
      {commentPart && <span className="text-graphite-muted">{commentPart}</span>}
    </>
  );
}

/**
 * Cobalt graphite code block:
 * Graphite surface, high-contrast paper ink, single Cobalt accent-2 for strings/flags, tabular line numbers.
 */
export function PrintCode({
  code,
  lang,
  showLineNumbers = true,
}: {
  code: string;
  lang: PrintLang;
  showLineNumbers?: boolean;
}) {
  const lines = code.split("\n");
  return (
    <pre className="overflow-x-auto bg-graphite p-5 font-mono text-[13px] leading-6 text-graphite-ink">
      <code>
        {lines.map((line, idx) => (
          <div key={idx} className="flex gap-4">
            {showLineNumbers && (
              <span
                aria-hidden="true"
                className="w-5 shrink-0 select-none text-right text-[11px] text-graphite-muted tabular-nums"
              >
                {String(idx + 1).padStart(2, "0")}
              </span>
            )}
            <span className="min-w-0 flex-1 whitespace-pre">{highlightGraphiteLine(line, lang)}</span>
          </div>
        ))}
      </code>
    </pre>
  );
}
