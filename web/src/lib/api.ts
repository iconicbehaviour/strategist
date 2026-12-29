export const API_URL = (process.env.NEXT_PUBLIC_API_URL || "http://localhost:7860").replace(/\/$/, "");

export type RetrievalMode = "hybrid_rerank" | "hybrid" | "dense";

export interface HealthResponse {
  status: string;
  backend: string;
  total_chunks: number;
  courses: Record<string, number>;
  auth_enabled: boolean;
  chat_model: string | null;
}

export interface SourceInfo {
  source_file: string;
  format: string;
  chunks: number;
  url?: string | null;
}

export interface CourseInfo {
  course_id: string;
  course_name: string;
  cognitive_lens: string;
  thinking_modes: string[];
  chunk_count: number;
  sources: SourceInfo[];
}

export interface TraceItem {
  course_id: string;
  course_name: string;
  sub_query: string;
  source_file: string;
  location: string;
  format: string;
  url?: string | null;
  citation: string;
  passed_threshold: boolean;
  scores: {
    rerank: number | null;
    dense: number | null;
    bm25: number | null;
    rrf: number | null;
  };
  excerpt: string;
}

export interface QueryResponse {
  question: string;
  answer: string;
  abstained: boolean;
  abstain_reason: string | null;
  mode: RetrievalMode;
  top_k: number;
  chat_model: string;
  active_courses: Record<string, number>;
  skipped_empty_courses: string[];
  selected_lenses: { course_id: string; sub_query: string }[];
  trace: TraceItem[];
  latency_ms: number;
}

function buildHeaders(passcode: string, extra?: HeadersInit): Headers {
  const headers = new Headers(extra);
  if (passcode) {
    headers.set("X-App-Passcode", passcode);
  }
  return headers;
}

async function parseError(res: Response): Promise<Error> {
  try {
    const body = await res.json();
    return new Error(body.detail || `Request failed (${res.status})`);
  } catch {
    return new Error(`Request failed (${res.status})`);
  }
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_URL}/health`, { cache: "no-store" });
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function fetchCourses(passcode: string): Promise<{ courses: CourseInfo[]; total_chunks: number }> {
  const res = await fetch(`${API_URL}/courses`, {
    headers: buildHeaders(passcode),
    cache: "no-store",
  });
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function runQuery(
  passcode: string,
  question: string,
  mode: RetrievalMode,
  topK: number
): Promise<QueryResponse> {
  const res = await fetch(`${API_URL}/query`, {
    method: "POST",
    headers: buildHeaders(passcode, { "Content-Type": "application/json" }),
    body: JSON.stringify({ question, mode, top_k: topK }),
  });
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function uploadCourseFile(
  passcode: string,
  courseId: string,
  file: File,
  replaceExisting: boolean
): Promise<{ parsed_chunks: number; added_chunks: number; source_file: string; total_course_chunks: number }> {
  const form = new FormData();
  form.append("course_id", courseId);
  form.append("replace_existing", String(replaceExisting));
  form.append("file", file);
  const res = await fetch(`${API_URL}/ingest/file`, {
    method: "POST",
    headers: buildHeaders(passcode),
    body: form,
  });
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function ingestCourseUrl(
  passcode: string,
  courseId: string,
  url: string,
  replaceExisting: boolean
): Promise<{ parsed_chunks: number; added_chunks: number; source_file: string; format: string; total_course_chunks: number }> {
  const res = await fetch(`${API_URL}/ingest/url`, {
    method: "POST",
    headers: buildHeaders(passcode, { "Content-Type": "application/json" }),
    body: JSON.stringify({ course_id: courseId, url, replace_existing: replaceExisting }),
  });
  if (!res.ok) throw await parseError(res);
  return res.json();
}

export async function deleteCourseSource(
  passcode: string,
  courseId: string,
  sourceFile: string
): Promise<{ total_course_chunks: number }> {
  const res = await fetch(`${API_URL}/sources`, {
    method: "DELETE",
    headers: buildHeaders(passcode, { "Content-Type": "application/json" }),
    body: JSON.stringify({ course_id: courseId, source_file: sourceFile }),
  });
  if (!res.ok) throw await parseError(res);
  return res.json();
}
