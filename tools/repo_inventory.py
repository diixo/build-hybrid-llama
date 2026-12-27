"""Offline inventory. All candidates stay visible, including malformed addresses."""
from collections import defaultdict
import re

from tools.arxiv_index import RESEARCH, read_rows
from tools.arxiv_search import sources


FIRST = (
    "xrazymee/shared-causal-binding-interface", "jibsil/dualgoose",
    "guoyuchen1/dlm-factual-access", "lemon-cmd/associative-memory-and-language-diffusion",
    "darpanaswal/dlig", "liqiiiii/dllm-survey", "vila-lab/awesome-dlms",
    "aim-uofa/dllm-midtruth", "furiosa-ai/parallelbench", "pengzhangzhi/open-dllm",
    "tohoku-nlp/sumi",
)
BASE = "https://github.com/"
# Confirmed redirects. Keep the spelling found in the PDF on the original edge.
RENAMED = {
    BASE + "liqiiiii/awesome-discrete-diffusion-llm_mllm": BASE + "liqiiiii/dllm-survey",
    BASE + "zhziszz/dllm-trainer": BASE + "zhziszz/dllm",
}


def norm(url):
    return url.strip().rstrip("/").lower().removesuffix(".git")


# A queue hint only. A citation in someone else's survey is not enough.
CATALOGUE = re.compile(r"(?:^|[-_.])(?:survey|awesome|papers|paper[-_.]arxiv)(?:$|[-_.])", re.I)
LANGUAGE = re.compile(r"dllms?|(?:^|[-_.])dlms?(?:$|[-_.])|text|nlp|discrete|llm|[-_.]lm[-_.]", re.I)


def survey_priority(url, sources, analysis=None):
    project = norm(url).removeprefix(BASE)
    name = project.rsplit("/", 1)[-1]
    direct = any(re.search(r"\bsurvey\b", s.get("title", ""), re.I)
                 and (s.get("metadata") or any(1 in pages for pages in s.get("pdf", {}).values()))
                 for s in sources)
    # 2505.05215v1 p. 1 explicitly labels this repository "Survey Project".
    identified = project == "taylorjocelyn/diffusion-model-quantization"
    screen_hit = (analysis and "survey" in analysis.get("topics", {})
                  and analysis.get("arxiv_count", 0) >= 10)
    if not (CATALOGUE.search(name) or direct or identified or screen_hit):
        return None
    if LANGUAGE.search(name) and re.search("diffusion|dlms?|dllms?", name):
        return -3
    return -2 if "survey" in name or direct or identified else -1


def inventory(library, research=RESEARCH, extra=None):
    known, edges, _ = sources(research)
    aliases = dict(RENAMED)
    for url, row in known.items():
        if row.get("github_canonical"):
            aliases[norm(url)] = norm(BASE + row["github_canonical"])
    for group in edges.values():
        for edge in group:
            if edge.get("pdf_alias"):
                aliases[norm(edge["pdf_alias"])] = norm(edge["repo"])

    origins = defaultdict(list)
    priorities = {}

    def add(url, rank, **evidence):
        key = aliases.get(norm(url), norm(url))
        origins[key].append(dict(evidence, original=url))
        name = key.removeprefix(BASE)
        if name in FIRST:
            rank = FIRST.index(name)
        priorities[key] = min(priorities.get(key, rank), rank)

    for paper in read_rows(library / "pdf_repositories.jsonl"):
        title = paper["title"]
        for ref in paper["repositories"]:
            first = any(1 in pages for pages in ref["pdf"].values())
            survey = re.search(r"\bsurvey\b", title, re.I)
            if survey and (first or ref["metadata"]):
                rank = 20
            elif (first or ref["metadata"]) and re.search(
                    r"language|text |dLLM|retriev|associative|uniform diffusion", title, re.I):
                rank = 30
            else:
                rank = 50 if first or ref["metadata"] else 60
            add(ref["repo"], rank, version=paper["version"], title=title, pdf=ref["pdf"],
                metadata=ref["metadata"], previous=ref["status"])

    # Metadata for a withdrawn revision must not be attributed to its local fallback.
    for row in read_rows(research / "github_candidates.jsonl"):
        add(row["repository"], 55, version=row["paper"].rsplit("/", 1)[1], source="metadata")
    for row in known.values():
        add(row["url"], 40, source="registry", readme=row["readme"])
    for group in edges.values():
        for edge in group:
            add(edge["repo"], 40, version=edge["version"], source="registry",
                readme=edge["readme"], code=edge.get("code"))
    add(BASE + "aim-uofa/dLLM-MidTruth", 20, version="2508.09138v3",
        source="LatentCoT-Horizon@687eb6d README.md L320")
    if extra:
        for row in read_rows(extra):
            add(row["repo"], 45, source=row["source"])
    for key, items in origins.items():
        priority = survey_priority(key, items)
        if priority is not None:
            priorities[key] = priority
    for key in sorted(origins, key=lambda x: (priorities[x], x)):
        yield dict(url=key, priority=priorities[key], sources=origins[key])


TOPICS = {
    "survey": r"\bsurvey\b|awesome[- ]|curated list",
    "uniform": r"\buniform\b|\bGIDD\b",
    "retrieval": r"key[- ]value|associative|recall|retrieval|binding",
    "sampling": r"sampl(?:e|ing)|decod(?:e|ing)|inference",
    "training": r"train(?:ing)?\b|fine[- ]?tun(?:e|ing)",
    "evaluation": r"benchmark|evaluat(?:e|ion)",
}
PAPER = re.compile(r"(?:arxiv\.org/(?:pdf|abs)/|arxiv\s*:\s*)(\d{4}\.\d{4,5})(?:v\d+)?(?!\w)", re.I)


def screen(body, evidence):
    """Extract evidence for a reader. A match alone establishes no project role."""
    text = body.decode("utf-8", errors="replace")
    ids = set(PAPER.findall(text))
    wanted = {e["version"].split("v")[0] for e in evidence if e.get("version")}
    hits = {}
    for name, pattern in TOPICS.items():
        m = re.search(pattern, text, re.I)
        if m:
            hits[name] = text.count("\n", 0, m.start()) + 1
    return dict(heading=next((x.strip("# ")[:150] for x in text.splitlines()
                              if x.startswith("# ")), ""),
                topics=hits, matched=sorted(ids & wanted), arxiv_count=len(ids))
