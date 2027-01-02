"use client";

import { useEffect, useState } from "react";
import ReactMarkdown from "react-markdown";
import {
  AlertCircle,
  BookOpen,
  ChevronDown,
  ChevronUp,
  ExternalLink,
  Link2,
  Loader2,
  Lock,
  LogOut,
  MessageSquare,
  Send,
  Trash2,
  Upload,
} from "lucide-react";
import {
  API_URL,
  type CourseInfo,
  deleteCourseSource,
  fetchCourses,
  fetchHealth,
  type HealthResponse,
  ingestCourseUrl,
  type QueryResponse,
  type RetrievalMode,
  runQuery,
  uploadCourseFile,
} from "@/lib/api";

const STARTER_QUESTIONS = [
  "A mid-sized healthcare company wants to launch an internal GenAI clinical assistant. How should we frame the problem, validate it with doctors, and ensure it builds a real competitive moat?",
  "How do causal loop diagrams and feedback loops help diagnose unintended consequences?",
  "What is the difference between reintermediation and infomediation in technology strategy?",
];

export default function Home() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [healthError, setHealthError] = useState<string | null>(null);
  const [passcode, setPasscode] = useState("");
  const [passcodeInput, setPasscodeInput] = useState("");
  const [unlocked, setUnlocked] = useState(false);
  const [authError, setAuthError] = useState<string | null>(null);

  const [tab, setTab] = useState<"chat" | "kb">("chat");
  const [courses, setCourses] = useState<CourseInfo[]>([]);
  const [totalChunks, setTotalChunks] = useState(0);

  const [question, setQuestion] = useState("");
  const [mode, setMode] = useState<RetrievalMode>("hybrid_rerank");
  const [topK, setTopK] = useState(3);
  const [loadingQuery, setLoadingQuery] = useState(false);
  const [queryError, setQueryError] = useState<string | null>(null);
  const [history, setHistory] = useState<QueryResponse[]>([]);
  const [openTraces, setOpenTraces] = useState<Record<number, boolean>>({});

  const [uploadCourse, setUploadCourse] = useState("genai_business_strategy");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [urlInput, setUrlInput] = useState("");
  const [replaceExisting, setReplaceExisting] = useState(true);
  const [ingesting, setIngesting] = useState(false);
  const [ingestStatus, setIngestStatus] = useState<string | null>(null);
  const [ingestError, setIngestError] = useState<string | null>(null);

  async function refreshCourses(code: string) {
    const data = await fetchCourses(code);
    setCourses(data.courses);
    setTotalChunks(data.total_chunks);
  }

  useEffect(() => {
    let active = true;
    (async () => {
      try {
        const h = await fetchHealth();
        if (!active) return;
        setHealth(h);
        setTotalChunks(h.total_chunks);
        const saved = sessionStorage.getItem("strategist_passcode") || "";
        if (!h.auth_enabled) {
          setUnlocked(true);
          await refreshCourses("");
        } else if (saved) {
          try {
            await refreshCourses(saved);
            setPasscode(saved);
            setUnlocked(true);
          } catch {
            sessionStorage.removeItem("strategist_passcode");
          }
        }
      } catch (err) {
        if (!active) return;
        setHealthError(err instanceof Error ? err.message : "Could not reach backend API.");
      }
    })();
    return () => {
      active = false;
    };
  }, []);

  async function handleUnlock(e: React.FormEvent) {
    e.preventDefault();
    setAuthError(null);
    try {
      await refreshCourses(passcodeInput);
      setPasscode(passcodeInput);
      sessionStorage.setItem("strategist_passcode", passcodeInput);
      setUnlocked(true);
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Invalid passcode.");
    }
  }

  function handleLogout() {
    sessionStorage.removeItem("strategist_passcode");
    setPasscode("");
    setPasscodeInput("");
    setUnlocked(false);
  }

  async function handleAsk(promptOverride?: string) {
    const q = (promptOverride ?? question).trim();
    if (!q || loadingQuery) return;
    setLoadingQuery(true);
    setQueryError(null);
    try {
      const result = await runQuery(passcode, q, mode, topK);
      setHistory((prev) => [result, ...prev]);
      setOpenTraces((prev) => ({ ...prev, [0]: true }));
      if (!promptOverride) setQuestion("");
    } catch (err) {
      setQueryError(err instanceof Error ? err.message : "Query failed.");
    } finally {
      setLoadingQuery(false);
    }
  }

  async function handleFileUpload(e: React.FormEvent) {
    e.preventDefault();
    if (!uploadFile || ingesting) return;
    setIngesting(true);
    setIngestStatus(null);
    setIngestError(null);
    try {
      const res = await uploadCourseFile(passcode, uploadCourse, uploadFile, replaceExisting);
      setIngestStatus(
        `Indexed ${res.added_chunks} new chunk(s) from "${res.source_file}" (${res.parsed_chunks} parsed).`
      );
      setUploadFile(null);
      await refreshCourses(passcode);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setIngesting(false);
    }
  }

  async function handleUrlSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!urlInput.trim() || ingesting) return;
    setIngesting(true);
    setIngestStatus(null);
    setIngestError(null);
    try {
      const res = await ingestCourseUrl(passcode, uploadCourse, urlInput.trim(), replaceExisting);
      setIngestStatus(
        `Fetched [${res.format}] "${res.source_file}" and indexed ${res.added_chunks} new chunk(s).`
      );
      setUrlInput("");
      await refreshCourses(passcode);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "URL ingestion failed.");
    } finally {
      setIngesting(false);
    }
  }

  async function handleDeleteSource(courseId: string, sourceFile: string) {
    if (!confirm(`Delete all indexed chunks for "${sourceFile}"?`)) return;
    setIngestError(null);
    setIngestStatus(null);
    try {
      await deleteCourseSource(passcode, courseId, sourceFile);
      setIngestStatus(`Deleted "${sourceFile}" from ${courseId}.`);
      await refreshCourses(passcode);
    } catch (err) {
      setIngestError(err instanceof Error ? err.message : "Delete failed.");
    }
  }

  if (healthError) {
    return (
      <main className="mx-auto flex min-h-screen max-w-lg flex-col items-center justify-center p-6 text-center">
        <AlertCircle className="mb-3 h-10 w-10 text-amber-400" />
        <h1 className="text-xl font-semibold">Backend Unreachable</h1>
        <p className="mt-2 text-sm text-slate-400">{healthError}</p>
        <p className="mt-2 rounded bg-slate-900 px-3 py-1.5 font-mono text-xs text-slate-300">
          API_URL: {API_URL}
        </p>
        <p className="mt-3 text-xs text-slate-500">
          If running on a free cloud backend, it may be waking up (~30–60s). Refresh shortly.
        </p>
      </main>
    );
  }

  if (!health) {
    return (
      <main className="flex min-h-screen items-center justify-center text-slate-400">
        <Loader2 className="mr-2 h-5 w-5 animate-spin" /> Connecting to Strategist API...
      </main>
    );
  }

  if (!unlocked) {
    return (
      <main className="mx-auto flex min-h-screen max-w-sm flex-col justify-center p-6">
        <div className="rounded-2xl border border-slate-800 bg-slate-900/70 p-6 shadow-xl">
          <div className="mb-4 flex items-center gap-2 text-sky-400">
            <Lock className="h-5 w-5" />
            <span className="text-xs font-semibold uppercase tracking-wider">Private Access</span>
          </div>
          <h1 className="text-xl font-semibold">NYU Strategist</h1>
          <p className="mt-1 text-sm text-slate-400">
            Enter your app passcode to query coursework and manage uploads.
          </p>
          <form onSubmit={handleUnlock} className="mt-5 space-y-3">
            <input
              type="password"
              value={passcodeInput}
              onChange={(e) => setPasscodeInput(e.target.value)}
              placeholder="Passcode"
              className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm outline-none focus:border-sky-500"
              autoFocus
            />
            {authError && <p className="text-xs text-rose-400">{authError}</p>}
            <button
              type="submit"
              className="w-full rounded-lg bg-sky-500 px-4 py-2 text-sm font-medium text-slate-950 transition hover:bg-sky-400"
            >
              Unlock
            </button>
          </form>
        </div>
      </main>
    );
  }

  return (
    <div className="mx-auto max-w-5xl px-4 py-6 sm:px-6">
      {/* Header */}
      <header className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <h1 className="text-xl font-semibold tracking-tight text-white">NYU Strategist</h1>
          <p className="text-xs text-slate-400">
            {totalChunks} indexed chunks &middot; {health.chat_model || "Gemini"} &middot;{" "}
            {health.backend.startsWith("Pinecone")
              ? "Pinecone"
              : health.backend.startsWith("Qdrant Cloud")
              ? "Qdrant Cloud"
              : "Qdrant Local"}
          </p>
        </div>

        <div className="flex items-center gap-2">
          <button
            onClick={() => setTab("chat")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
              tab === "chat"
                ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            }`}
          >
            <MessageSquare className="h-4 w-4" /> Strategist
          </button>
          <button
            onClick={() => setTab("kb")}
            className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-sm font-medium transition ${
              tab === "kb"
                ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/40"
                : "text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            }`}
          >
            <BookOpen className="h-4 w-4" /> Knowledge Base
          </button>
          {health.auth_enabled && (
            <button
              onClick={handleLogout}
              title="Lock"
              className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-200"
            >
              <LogOut className="h-4 w-4" />
            </button>
          )}
        </div>
      </header>

      {/* Course lens strip */}
      <section className="mt-4 grid grid-cols-2 gap-2 sm:grid-cols-4">
        {courses.map((c) => {
          const active = c.chunk_count > 0;
          return (
            <div
              key={c.course_id}
              className={`rounded-xl border px-3 py-2 text-xs ${
                active
                  ? "border-slate-700 bg-slate-900/70 text-slate-200"
                  : "border-slate-800/70 bg-slate-950/40 text-slate-500"
              }`}
            >
              <div className="truncate font-medium">{c.course_name}</div>
              <div className="mt-0.5 text-[11px] opacity-80">
                {active ? `${c.chunk_count} chunks` : "Empty (skipped)"}
              </div>
            </div>
          );
        })}
      </section>

      {tab === "chat" ? (
        <main className="mt-6 space-y-6">
          {/* Prompt Composer */}
          <div className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4">
            <textarea
              rows={3}
              value={question}
              onChange={(e) => setQuestion(e.target.value)}
              onKeyDown={(e) => {
                if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
                  e.preventDefault();
                  handleAsk();
                }
              }}
              placeholder="Ask a strategy question across your NYU coursework..."
              className="w-full resize-none rounded-lg border border-slate-800 bg-slate-950 px-3 py-2.5 text-sm text-slate-100 placeholder-slate-500 outline-none focus:border-sky-500"
            />
            <div className="mt-3 flex flex-wrap items-center justify-between gap-3">
              <div className="flex flex-wrap items-center gap-2 text-xs text-slate-400">
                <label className="flex items-center gap-1.5">
                  Mode
                  <select
                    value={mode}
                    onChange={(e) => setMode(e.target.value as RetrievalMode)}
                    className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
                  >
                    <option value="hybrid_rerank">Hybrid + Rerank</option>
                    <option value="hybrid">Hybrid (RRF)</option>
                    <option value="dense">Dense only</option>
                  </select>
                </label>
                <label className="flex items-center gap-1.5">
                  Top-K
                  <select
                    value={topK}
                    onChange={(e) => setTopK(Number(e.target.value))}
                    className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-slate-200"
                  >
                    <option value={2}>2</option>
                    <option value={3}>3</option>
                    <option value={4}>4</option>
                  </select>
                </label>
              </div>
              <button
                onClick={() => handleAsk()}
                disabled={loadingQuery || !question.trim()}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-sm font-medium text-slate-950 transition hover:bg-sky-400 disabled:cursor-not-allowed disabled:opacity-50"
              >
                {loadingQuery ? <Loader2 className="h-4 w-4 animate-spin" /> : <Send className="h-4 w-4" />}
                Ask
              </button>
            </div>
            {history.length === 0 && (
              <div className="mt-3 flex flex-wrap gap-2">
                {STARTER_QUESTIONS.map((sq) => (
                  <button
                    key={sq}
                    onClick={() => handleAsk(sq)}
                    className="rounded-full border border-slate-800 bg-slate-950/60 px-3 py-1 text-left text-xs text-slate-400 transition hover:border-slate-600 hover:text-slate-200"
                  >
                    {sq.length > 72 ? sq.slice(0, 72) + "…" : sq}
                  </button>
                ))}
              </div>
            )}
            {queryError && <p className="mt-3 text-xs text-rose-400">{queryError}</p>}
          </div>

          {/* Results */}
          <div className="space-y-4">
            {history.map((item, idx) => {
              const traceOpen = Boolean(openTraces[idx]);
              return (
                <article
                  key={`${idx}-${item.latency_ms}`}
                  className="rounded-2xl border border-slate-800 bg-slate-900/50 p-5"
                >
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <h2 className="text-sm font-semibold text-white">{item.question}</h2>
                    <span className="shrink-0 rounded-full bg-slate-800 px-2.5 py-0.5 text-[11px] text-slate-400">
                      {item.mode} &middot; {item.latency_ms}ms
                    </span>
                  </div>

                  {item.abstained && (
                    <div className="mt-3 flex items-center gap-2 rounded-lg border border-amber-500/30 bg-amber-500/10 px-3 py-2 text-xs text-amber-200">
                      <AlertCircle className="h-4 w-4 shrink-0" />
                      Abstained ({item.abstain_reason}) — avoided guessing outside indexed evidence.
                    </div>
                  )}

                  <div className="prose prose-invert prose-sm mt-4 max-w-none leading-relaxed text-slate-200">
                    <ReactMarkdown>{item.answer}</ReactMarkdown>
                  </div>

                  {/* Retrieval Trace */}
                  <div className="mt-4 border-t border-slate-800 pt-3">
                    <button
                      onClick={() => setOpenTraces((prev) => ({ ...prev, [idx]: !prev[idx] }))}
                      className="flex items-center gap-1.5 text-xs font-medium text-slate-400 hover:text-slate-200"
                    >
                      {traceOpen ? <ChevronUp className="h-3.5 w-3.5" /> : <ChevronDown className="h-3.5 w-3.5" />}
                      Retrieval Trace ({item.selected_lenses.length} lens
                      {item.selected_lenses.length === 1 ? "" : "es"}, {item.trace.length} candidates)
                    </button>

                    {traceOpen && (
                      <div className="mt-3 space-y-2">
                        {item.selected_lenses.map((l) => (
                          <div key={l.course_id} className="text-xs text-slate-400">
                            <span className="font-mono text-sky-300">{l.course_id}</span> &rarr; &ldquo;
                            {l.sub_query}&rdquo;
                          </div>
                        ))}
                        {item.trace.map((t, ti) => (
                          <div
                            key={`${t.citation}-${ti}`}
                            className={`rounded-lg border p-3 text-xs ${
                              t.passed_threshold
                                ? "border-slate-700/80 bg-slate-950/70"
                                : "border-slate-800/60 bg-slate-950/30 opacity-65"
                            }`}
                          >
                            <div className="flex flex-wrap items-center justify-between gap-2">
                              <span className="font-medium text-slate-200">
                                {t.citation}{" "}
                                {t.url && (
                                  <a
                                    href={t.url}
                                    target="_blank"
                                    rel="noreferrer"
                                    className="inline-flex items-center text-sky-400 hover:underline"
                                  >
                                    <ExternalLink className="ml-1 h-3 w-3" />
                                  </a>
                                )}
                              </span>
                              <span
                                className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                                  t.passed_threshold
                                    ? "bg-emerald-500/15 text-emerald-300"
                                    : "bg-amber-500/15 text-amber-300"
                                }`}
                              >
                                {t.passed_threshold ? "PASS" : "LOW"}
                              </span>
                            </div>
                            <div className="mt-1 font-mono text-[11px] text-slate-400">
                              {t.scores.rerank !== null && `rerank=${t.scores.rerank.toFixed(3)} `}
                              {t.scores.dense !== null && `dense=${t.scores.dense.toFixed(3)} `}
                              {t.scores.bm25 !== null && `bm25=${t.scores.bm25.toFixed(2)} `}
                              {t.scores.rrf !== null && `rrf=${t.scores.rrf.toFixed(4)}`}
                            </div>
                            <p className="mt-1.5 line-clamp-3 text-slate-400">{t.excerpt}</p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </article>
              );
            })}
          </div>
        </main>
      ) : (
        <main className="mt-6 space-y-6">
          {/* Upload / URL Forms */}
          <div className="grid gap-4 md:grid-cols-2">
            <form
              onSubmit={handleFileUpload}
              className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3"
            >
              <div className="flex items-center gap-2 text-sm font-medium text-white">
                <Upload className="h-4 w-4 text-sky-400" /> Upload Document
              </div>
              <select
                value={uploadCourse}
                onChange={(e) => setUploadCourse(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200"
              >
                {courses.map((c) => (
                  <option key={c.course_id} value={c.course_id}>
                    {c.course_name}
                  </option>
                ))}
              </select>
              <input
                type="file"
                accept=".pdf,.pptx,.md,.txt"
                onChange={(e) => setUploadFile(e.target.files?.[0] || null)}
                className="w-full text-xs text-slate-400 file:mr-3 file:rounded-md file:border-0 file:bg-slate-800 file:px-3 file:py-1.5 file:text-xs file:font-medium file:text-slate-200 hover:file:bg-slate-700"
              />
              <label className="flex items-center gap-2 text-xs text-slate-400">
                <input
                  type="checkbox"
                  checked={replaceExisting}
                  onChange={(e) => setReplaceExisting(e.target.checked)}
                />
                Replace existing chunks if same filename
              </label>
              <button
                type="submit"
                disabled={!uploadFile || ingesting}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-sm font-medium text-slate-950 hover:bg-sky-400 disabled:opacity-50"
              >
                {ingesting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Upload className="h-4 w-4" />}
                Upload &amp; Index
              </button>
            </form>

            <form
              onSubmit={handleUrlSubmit}
              className="rounded-2xl border border-slate-800 bg-slate-900/60 p-4 space-y-3"
            >
              <div className="flex items-center gap-2 text-sm font-medium text-white">
                <Link2 className="h-4 w-4 text-sky-400" /> Add Web Article or YouTube URL
              </div>
              <select
                value={uploadCourse}
                onChange={(e) => setUploadCourse(e.target.value)}
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200"
              >
                {courses.map((c) => (
                  <option key={c.course_id} value={c.course_id}>
                    {c.course_name}
                  </option>
                ))}
              </select>
              <input
                type="url"
                value={urlInput}
                onChange={(e) => setUrlInput(e.target.value)}
                placeholder="https://... (article or YouTube video)"
                className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 text-sm text-slate-200 outline-none focus:border-sky-500"
              />
              <p className="text-[11px] text-slate-500">
                Note: Free-tier Gemini embeddings cap at ~1,000 chunks/day. Use local ingest for huge packs.
              </p>
              <button
                type="submit"
                disabled={!urlInput.trim() || ingesting}
                className="inline-flex items-center gap-1.5 rounded-lg bg-sky-500 px-4 py-2 text-sm font-medium text-slate-950 hover:bg-sky-400 disabled:opacity-50"
              >
                {ingesting ? <Loader2 className="h-4 w-4 animate-spin" /> : <Link2 className="h-4 w-4" />}
                Fetch &amp; Index
              </button>
            </form>
          </div>

          {ingestStatus && (
            <div className="rounded-lg border border-emerald-500/30 bg-emerald-500/10 px-3 py-2 text-xs text-emerald-200">
              {ingestStatus}
            </div>
          )}
          {ingestError && (
            <div className="rounded-lg border border-rose-500/30 bg-rose-500/10 px-3 py-2 text-xs text-rose-200">
              {ingestError}
            </div>
          )}

          {/* Indexed Sources List */}
          <div className="space-y-4">
            {courses.map((c) => (
              <section key={c.course_id} className="rounded-2xl border border-slate-800 bg-slate-900/50 p-4">
                <div className="flex items-center justify-between">
                  <h2 className="text-sm font-semibold text-white">{c.course_name}</h2>
                  <span className="text-xs text-slate-400">{c.chunk_count} chunks</span>
                </div>
                {c.sources.length === 0 ? (
                  <p className="mt-2 text-xs text-slate-500">No indexed sources yet.</p>
                ) : (
                  <ul className="mt-3 divide-y divide-slate-800/80 text-xs">
                    {c.sources.map((s) => (
                      <li key={s.source_file} className="flex items-center justify-between gap-2 py-2">
                        <div className="min-w-0 truncate">
                          <span className="mr-2 rounded bg-slate-800 px-1.5 py-0.5 font-mono text-[10px] uppercase text-slate-400">
                            {s.format}
                          </span>
                          <span className="text-slate-200">{s.source_file}</span>
                        </div>
                        <div className="flex shrink-0 items-center gap-3">
                          <span className="text-slate-500">{s.chunks} chunks</span>
                          <button
                            onClick={() => handleDeleteSource(c.course_id, s.source_file)}
                            title="Delete source"
                            className="text-slate-500 hover:text-rose-400"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </li>
                    ))}
                  </ul>
                )}
              </section>
            ))}
          </div>
        </main>
      )}
    </div>
  );
}
