import { useCallback, useEffect, useRef, useState } from "react";

const STEP_NAMES = {
  extract_entities_tool: "Picked out key entities",
  refine_query_tool: "Refined the query",
  search_documents: "Searched the documents",
  check_relevance: "Checked relevance",
  get_time_with_prefix: "Checked the time",
};

async function readError(response, fallback) {
  const data = await response.json().catch(() => ({}));
  return typeof data.detail === "string" ? data.detail : fallback;
}

function sourcesFrom(trace) {
  const found = new Map();
  for (const step of trace) {
    if (step.tool !== "search_documents") continue;
    try {
      for (const chunk of JSON.parse(step.output)) found.set(chunk.id, chunk);
    } catch {
      // A failed tool call returns plain text, which has no sources.
    }
  }
  return [...found];
}

export default function App() {
  const [docs, setDocs] = useState([]);
  const [off, setOff] = useState(new Set()); // documents excluded from search
  const [docError, setDocError] = useState("");
  const [uploading, setUploading] = useState(false);
  const [dragging, setDragging] = useState(false);
  const fileInput = useRef(null);

  const [question, setQuestion] = useState("");
  const [asked, setAsked] = useState("");
  const [result, setResult] = useState(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  const [seconds, setSeconds] = useState(0);
  const [active, setActive] = useState("");
  const [copied, setCopied] = useState(false);

  const loadDocs = useCallback(async () => {
    try {
      const response = await fetch("/documents");
      if (!response.ok) throw new Error();
      setDocs(await response.json());
    } catch {
      setDocError("Could not load documents. Is the API running on port 8000?");
    }
  }, []);
  useEffect(() => { loadDocs(); }, [loadDocs]);

  async function upload(files) {
    if (!files.length) return;
    setUploading(true);
    setDocError("");
    const problems = [];
    for (const file of files) {
      const body = new FormData();
      body.append("file", file);
      try {
        const response = await fetch("/documents", { method: "POST", body });
        if (!response.ok) problems.push(`${file.name}: ${await readError(response, "Upload failed.")}`);
      } catch {
        problems.push(`${file.name}: Could not reach the API.`);
      }
    }
    await loadDocs();
    setDocError(problems.join("\n"));
    setUploading(false);
  }

  async function remove(name) {
    if (!window.confirm(`Delete ${name}? This cannot be undone.`)) return;
    const response = await fetch(`/documents/${encodeURIComponent(name)}`, { method: "DELETE" });
    if (!response.ok) setDocError(await readError(response, "Could not delete the document."));
    setOff((previous) => { const next = new Set(previous); next.delete(name); return next; });
    loadDocs();
  }

  function toggle(name) {
    setOff((previous) => {
      const next = new Set(previous);
      next.has(name) ? next.delete(name) : next.add(name);
      return next;
    });
  }

  const enabled = docs.filter((d) => !off.has(d.name));
  const canAsk = !loading && question.trim() && enabled.length > 0;

  async function ask(text) {
    const q = text.trim();
    if (!q || loading || !enabled.length) return;
    setQuestion(q);
    setAsked(q);
    setResult(null);
    setError("");
    setActive("");
    setLoading(true);
    const started = performance.now();
    try {
      const response = await fetch("/ask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question: q,
          sources: enabled.length === docs.length ? null : enabled.map((d) => d.name),
        }),
      });
      if (!response.ok) throw new Error(await readError(response, "Request failed. Is the API running on port 8000?"));
      setResult(await response.json());
      setSeconds((performance.now() - started) / 1000);
    } catch (err) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  }

  async function copyAnswer() {
    await navigator.clipboard.writeText(result.answer);
    setCopied(true);
    setTimeout(() => setCopied(false), 1500);
  }

  function showSource(id) {
    setActive(id);
    document.getElementById(id)?.scrollIntoView({ block: "nearest" });
  }

  const sources = result ? sourcesFrom(result.trace) : [];
  const ids = new Set(sources.map(([id]) => id));
  // Turn [file.md#0] citations into buttons that highlight the source passage.
  const answer = (result?.answer || "").split(/(\[[^\[\]]+#\d+\])/).map((part, i) => {
    const id = part.slice(1, -1);
    return ids.has(id) ? <button key={i} className="cite" onClick={() => showSource(id)}>{id}</button> : part;
  });

  return (
    <>
      <header>
        <h1>Ask your documents</h1>
        <p>An agent searches, checks what it finds, then answers with sources.</p>
      </header>
      <main>
        <aside className="library">
          <h3>Documents</h3>
          <label
            className={`drop ${dragging ? "over" : ""}`}
            onDragOver={(e) => { e.preventDefault(); setDragging(true); }}
            onDragLeave={() => setDragging(false)}
            onDrop={(e) => { e.preventDefault(); setDragging(false); upload([...e.dataTransfer.files]); }}
          >
            <input
              ref={fileInput}
              type="file"
              multiple
              accept=".pdf,.docx,.md,.txt"
              onChange={(e) => { upload([...e.target.files]); e.target.value = ""; }}
            />
            <strong>{uploading ? "Reading files…" : "Add documents"}</strong>
            <span>Drop files here or click. PDF, Word, Markdown or text, up to 10 MB.</span>
          </label>
          {docError && <p className="error" role="alert">{docError}</p>}
          {!docs.length && !docError && <p className="muted">No documents yet. Add one to start asking.</p>}
          <ul>
            {docs.map((d) => (
              <li key={d.name}>
                <input
                  type="checkbox"
                  checked={!off.has(d.name)}
                  onChange={() => toggle(d.name)}
                  aria-label={`Search ${d.name}`}
                />
                <span className="doc">
                  <span className="name" title={d.name}>{d.name}</span>
                  <span className="muted">{d.chunks} passages</span>
                </span>
                <button className="remove" onClick={() => remove(d.name)} aria-label={`Delete ${d.name}`}>×</button>
              </li>
            ))}
          </ul>
          {docs.length > 0 && (
            <p className="muted scope">
              {enabled.length === docs.length ? "Searching all documents" : `Searching ${enabled.length} of ${docs.length}`}
            </p>
          )}
        </aside>

        <section className="conversation">
          <form onSubmit={(e) => { e.preventDefault(); ask(question); }}>
            <input
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              placeholder={docs.length ? "Ask a question about your documents" : "Add a document first"}
              aria-label="Question"
              maxLength={2000}
            />
            <button disabled={!canAsk}>{loading ? "Working" : "Ask"}</button>
          </form>
          {docs.length > 0 && !enabled.length && <p className="muted">Tick at least one document to search.</p>}

          <article aria-live="polite">
            {asked && <h2>{asked}</h2>}
            {loading && <p className="muted">Searching and checking the evidence…</p>}
            {error && <p className="error">{error}</p>}
            {result && (
              <>
                <p className="answer">{answer}</p>
                <div className="meta">
                  <span className="muted">{result.trace.length} steps · {seconds.toFixed(1)} s</span>
                  <button onClick={copyAnswer}>{copied ? "Copied" : "Copy answer"}</button>
                </div>
              </>
            )}
          </article>
        </section>

        <aside className="evidence">
          <h3>Agent steps</h3>
          {!result?.trace.length && <p className="muted">Each tool the agent calls will appear here.</p>}
          <ol>
            {result?.trace.map((step, i) => (
              <li key={i}>
                <details>
                  <summary>{STEP_NAMES[step.tool] || step.tool}</summary>
                  <pre>{typeof step.args === "string" ? step.args : JSON.stringify(step.args, null, 2)}</pre>
                </details>
              </li>
            ))}
          </ol>
          <h3>Retrieved passages</h3>
          {!sources.length && <p className="muted">Passages found by search will appear here.</p>}
          {sources.map(([id, chunk]) => (
            <blockquote key={id} id={id} className={id === active ? "active" : ""}>
              <strong>{id}</strong>
              {chunk.section && <em>{chunk.section}</em>}
              {chunk.text}
            </blockquote>
          ))}
        </aside>
      </main>
    </>
  );
}
