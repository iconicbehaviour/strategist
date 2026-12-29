import json
import re
from pathlib import Path

from pptx import Presentation
from pypdf import PdfReader

PROJECT_ROOT = Path(__file__).resolve().parent
REGISTRY_PATH = PROJECT_ROOT / "courses_registry.json"
KB_DIR = PROJECT_ROOT / "knowledge_base"

URL_RE = re.compile(r"https?://[^\s<>\"\)\]\},]+")

# Common slide-icon credit / university boilerplate domains to ignore.
IGNORED_SUBSTRINGS = (
    "thenounproject.com",
    "flaticon.com",
    "shutterstock.com",
    "istockphoto.com",
    "unsplash.com",
    "pexels.com",
    "gettyimages.com",
    "creativecommons.org",
    "engineering.nyu.edu/academics/code-of-conduct",
    "nyu.edu/csa",
    "library.nyu.edu",
    "brightspace.nyu.edu",
    "docs.google.com/forms",
    "zoom.us",
    "calendar.google.com",
)

# Likely paywalled domains — written commented out so ingest.py skips them by default.
PAYWALL_DOMAINS = (
    "nytimes.com",
    "wsj.com",
    "ft.com",
    "economist.com",
    "bloomberg.com",
    "hbr.org",
    "wired.com",
    "theinformation.com",
)


def clean_url(url: str) -> str:
    return url.strip().rstrip(".,;:)'\"")


def is_ignored(url: str) -> bool:
    low = url.lower()
    if low.startswith("mailto:"):
        return True
    return any(sub in low for sub in IGNORED_SUBSTRINGS)


def is_likely_paywall(url: str) -> bool:
    low = url.lower()
    return any(domain in low for domain in PAYWALL_DOMAINS)


def extract_pdf_urls(pdf_path: Path) -> set[str]:
    urls: set[str] = set()
    reader = PdfReader(str(pdf_path))
    for page in reader.pages:
        text = page.extract_text() or ""
        for raw in URL_RE.findall(text):
            cleaned = clean_url(raw)
            if cleaned and not is_ignored(cleaned):
                urls.add(cleaned)
        for annot in page.get("/Annots") or []:
            try:
                obj = annot.get_object()
                action = obj.get("/A")
                if action and "/URI" in action:
                    cleaned = clean_url(str(action["/URI"]))
                    if cleaned and not is_ignored(cleaned):
                        urls.add(cleaned)
            except Exception:
                continue
    return urls


def extract_pptx_urls(pptx_path: Path) -> set[str]:
    urls: set[str] = set()
    prs = Presentation(str(pptx_path))
    for slide in prs.slides:
        for shape in slide.shapes:
            if not getattr(shape, "has_text_frame", False):
                continue
            text = shape.text_frame.text or ""
            for raw in URL_RE.findall(text):
                cleaned = clean_url(raw)
                if cleaned and not is_ignored(cleaned):
                    urls.add(cleaned)
            for paragraph in shape.text_frame.paragraphs:
                for run in paragraph.runs:
                    if run.hyperlink and run.hyperlink.address:
                        cleaned = clean_url(run.hyperlink.address)
                        if cleaned.startswith("http") and not is_ignored(cleaned):
                            urls.add(cleaned)
    return urls


def main() -> None:
    with open(REGISTRY_PATH, encoding="utf-8") as f:
        registry = json.load(f)

    for course_id in registry:
        course_folder = KB_DIR / course_id
        if not course_folder.exists():
            continue

        by_url: dict[str, set[str]] = {}
        for file_path in sorted(course_folder.rglob("*")):
            if not file_path.is_file() or file_path.name.startswith("."):
                continue
            if ".web_cache" in file_path.parts:
                continue
            suffix = file_path.suffix.lower()
            try:
                if suffix == ".pdf":
                    found = extract_pdf_urls(file_path)
                elif suffix == ".pptx":
                    found = extract_pptx_urls(file_path)
                else:
                    continue
            except Exception as exc:
                print(f"[warn] Failed scanning {file_path.name}: {exc}")
                continue
            for url in found:
                by_url.setdefault(url, set()).add(file_path.name)

        if not by_url:
            print(f"[{course_id}] No reading URLs found.")
            continue

        links_path = course_folder / "links.txt"
        existing_text = links_path.read_text(encoding="utf-8") if links_path.exists() else ""
        new_lines: list[str] = []

        if not links_path.exists():
            new_lines.extend([
                f"# Reading links for {course_id}",
                "# One URL per line. Lines starting with # are ignored by ingest.py.",
                "# Review, uncomment any paywalled links you have public access to, or save paywalled articles as .md/.txt.",
                "",
            ])

        added = 0
        for url in sorted(by_url):
            if url in existing_text:
                continue
            sources = ", ".join(sorted(by_url[url]))
            if is_likely_paywall(url):
                new_lines.append(f"# [paywall/verify] {url}  # from: {sources}")
            else:
                new_lines.append(f"{url}  # from: {sources}")
            added += 1

        if added:
            with open(links_path, "a", encoding="utf-8") as out:
                if existing_text and not existing_text.endswith("\n"):
                    out.write("\n")
                out.write("\n".join(new_lines) + "\n")
            print(f"[{course_id}] Added {added} link(s) to {links_path}")
        else:
            print(f"[{course_id}] links.txt already up to date ({len(by_url)} URL(s) tracked).")


if __name__ == "__main__":
    main()
