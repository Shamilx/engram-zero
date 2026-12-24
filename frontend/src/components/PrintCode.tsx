import React from "react";

type PrintLang = "python" | "bash" | "json";

function highlightLightLine(line: string, lang: PrintLang): React.ReactNode {
  const trimmed = line.trim();
  if ((lang === "bash" || lang === "python") && trimmed.startsWith("#")) {
    return <span className="text-muted">{line}</span>;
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
      ? /("[^"]*"|'[^']*'|\b(?:from|import|print|True|False|None|return|def|class)\b|\b\d+(?:\.\d+)?\b)/g
      : /("[^"]*"|'[^']*'|--[a-zA-Z0-9-]+|\b(?:pip|install|engram|serve|keygen|inspect|migrate|bench|stress|curl|export)\b)/g;

  const parts = codePart.split(regex);

  return (
    <>
      {parts.map((tok, i) => {
        if (!tok) return null;
        if (lang === "json") {
          if (/^"[^"]*"\s*:$/.test(tok)) {
            return (
              <span key={i} className="font-semibold text-ink">
                {tok}
              </span>
            );
          }
          if (/^"[^"]*"$/.test(tok)) {
            return (
              <span key={i} className="text-signal-deep">
                {tok}
              </span>
            );
          }
          if (/^(true|false|null|\d+(\.\d+)?)$/.test(tok)) {
            return (
              <span key={i} className="font-semibold text-ink">
                {tok}
              </span>
            );
          }
          return (
            <span key={i} className="text-ink-2">
              {tok}
            </span>
          );
        }

        if (/^["']/.test(tok)) {
          return (
            <span key={i} className="text-signal-deep">
              {tok}
            </span>
          );
        }
        if (
          lang === "python" &&
          /^(from|import|print|True|False|None|return|def|class)$/.test(tok)
        ) {
          return (
            <span key={i} className="font-semibold text-ink">
              {tok}
            </span>
          );
        }
        if (
          lang === "bash" &&
          /^(pip|install|engram|serve|keygen|inspect|migrate|bench|stress|curl|export)$/.test(
            tok
          )
        ) {
          return (
            <span key={i} className="font-semibold text-ink">
              {tok}
            </span>
          );
        }
        if (lang === "bash" && tok.startsWith("--")) {
          return (
            <span key={i} className="text-signal-deep">
              {tok}
            </span>
          );
        }
        return (
          <span key={i} className="text-ink">
            {tok}
          </span>
        );
      })}
      {commentPart && <span className="text-muted">{commentPart}</span>}
    </>
  );
}

/**
 * Swiss Print Syntax Highlighter designed strictly for light paper (#FFFFFF / #F4F4F2):
 * High-contrast black ink keywords, Swiss Vermilion strings/flags, muted comments, tabular line numbers.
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
    <pre className="overflow-x-auto bg-paper p-5 font-mono text-xs leading-7 text-ink sm:text-[13px]">
      <code>
        {lines.map((line, idx) => (
          <div key={idx} className="flex gap-5">
            {showLineNumbers && (
              <span
                aria-hidden="true"
                className="w-5 shrink-0 select-none text-right text-[11px] text-muted/65 tabular-nums"
              >
                {String(idx + 1).padStart(2, "0")}
              </span>
            )}
            <span className="min-w-0 flex-1">{highlightLightLine(line, lang)}</span>
          </div>
        ))}
      </code>
    </pre>
  );
}
