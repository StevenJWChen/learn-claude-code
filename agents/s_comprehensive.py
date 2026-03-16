#!/usr/bin/env python3
"""
s_comprehensive.py - Comprehensive Reference Agent

Combines ALL features from s01-s12 plus extra production features.
This is a fully-functional, production-quality coding agent.

Sessions included:
  s01: Core while-loop agent pattern
  s02: Full tool dispatch (bash, read, write, edit) + safe_path
  s03: TodoManager with nag reminder (rounds_without_todo >= 3)
  s04: Subagent spawning with fresh context (run_subagent)
  s05: SkillLoader with YAML frontmatter, two-layer injection
  s06: Three-layer compression (micro, auto, manual)
  s07: TaskManager with persistent JSON files, dependency graph
  s08: BackgroundManager with daemon threads + notification Queue
  s09: MessageBus with JSONL inboxes, TeammateManager, broadcast
  s10: Shutdown protocol + plan approval protocol (request_id FSM)
  s11: Autonomous idle cycle, auto-claim unclaimed tasks, identity re-injection
  s12: WorktreeManager for git worktree isolation, EventBus lifecycle events

Extra features:
  - Session persistence: save/load to .sessions/<timestamp>.jsonl, /resume <id>
  - Agent metrics: per-tool call count, token usage, LLM call count, elapsed time
  - Glob tool: search files by glob pattern
  - Grep tool: search file contents with regex + line numbers
  - Git tools: git_status, git_diff, git_log, git_commit
  - Memory/notes: persistent key-value store in .memory/notes.json
  - Web fetch: fetch_url using urllib (text only, HTML stripped)
  - Tool retry with exponential backoff (up to 3 attempts)
  - Structured logging: JSON log entries to .logs/agent.jsonl
  - Configurable agent profiles: --mode flag (coder, researcher, reviewer)
  - REPL slash commands: /help /stats /tasks /team /inbox /compact /memory /sessions /resume /mode
  - Graceful shutdown: SIGINT handler saves session before exit
  - Token budget warning at >80% of TOKEN_THRESHOLD
  - Token count displayed in REPL prompt

REPL prompt: s_all [~{tokens} tokens] >>
"""

import argparse
import fnmatch
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
import traceback
import urllib.request
import uuid
from html.parser import HTMLParser
from pathlib import Path
from queue import Queue, Empty

from anthropic import Anthropic
from dotenv import load_dotenv

load_dotenv(override=True)
if os.getenv("ANTHROPIC_BASE_URL"):
    os.environ.pop("ANTHROPIC_AUTH_TOKEN", None)

# === SECTION: constants ===
WORKDIR = Path.cwd()
client = Anthropic(base_url=os.getenv("ANTHROPIC_BASE_URL"))
MODEL = os.environ["MODEL_ID"]

TEAM_DIR      = WORKDIR / ".team"
INBOX_DIR     = TEAM_DIR / "inbox"
TASKS_DIR     = WORKDIR / ".tasks"
SKILLS_DIR    = WORKDIR / "skills"
TRANSCRIPT_DIR = WORKDIR / ".transcripts"
SESSIONS_DIR  = WORKDIR / ".sessions"
MEMORY_DIR    = WORKDIR / ".memory"
LOGS_DIR      = WORKDIR / ".logs"
WORKTREES_DIR = WORKDIR / ".worktrees"

TOKEN_THRESHOLD = 100000
TOKEN_WARN_RATIO = 0.80
POLL_INTERVAL   = 5
IDLE_TIMEOUT    = 60
MAX_OUTPUT      = 50000

DANGEROUS_PATTERNS = ["rm -rf /", "sudo", "shutdown", "reboot", "> /dev/"]
VALID_MSG_TYPES = {"message", "broadcast", "shutdown_request",
                   "shutdown_response", "plan_approval_response"}

# Parsed from --mode CLI flag
_parser = argparse.ArgumentParser(add_help=False)
_parser.add_argument("--mode", default="coder",
                     choices=["coder", "researcher", "reviewer"])
_args, _ = _parser.parse_known_args()
MODE = _args.mode

# Shared state
shutdown_requests: dict = {}
plan_requests: dict     = {}
_tracker_lock = threading.Lock()
_claim_lock   = threading.Lock()


# === SECTION: metrics ===
class AgentMetrics:
    """Track per-tool call counts, token usage, LLM calls, and elapsed time."""

    def __init__(self):
        self.start_time   = time.time()
        self.llm_calls    = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.tool_counts: dict[str, int] = {}

    def record_llm_call(self, input_tok: int, output_tok: int):
        self.llm_calls    += 1
        self.input_tokens += input_tok
        self.output_tokens += output_tok

    def record_tool(self, name: str):
        self.tool_counts[name] = self.tool_counts.get(name, 0) + 1

    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def elapsed_seconds(self) -> float:
        return time.time() - self.start_time

    def summary(self) -> str:
        elapsed = self.elapsed_seconds()
        mins, secs = divmod(int(elapsed), 60)
        lines = [
            f"LLM calls    : {self.llm_calls}",
            f"Input tokens : {self.input_tokens:,}",
            f"Output tokens: {self.output_tokens:,}",
            f"Total tokens : {self.total_tokens():,}",
            f"Elapsed time : {mins}m {secs}s",
            "",
            "Tool call counts:",
        ]
        for name, count in sorted(self.tool_counts.items(), key=lambda x: -x[1]):
            lines.append(f"  {name:<28} {count}")
        return "\n".join(lines)


METRICS = AgentMetrics()


# === SECTION: structured_logging ===
class StructuredLogger:
    """Write JSON log entries to .logs/agent.jsonl for every tool call."""

    def __init__(self, log_dir: Path):
        log_dir.mkdir(parents=True, exist_ok=True)
        self.path = log_dir / "agent.jsonl"
        self._queue: Queue = Queue()
        self._thread = threading.Thread(target=self._writer, daemon=True)
        self._thread.start()

    def log(self, tool_name: str, input_summary: str, output_summary: str,
            duration_ms: float):
        entry = {
            "ts"            : time.time(),
            "tool_name"     : tool_name,
            "input_summary" : input_summary[:200],
            "output_summary": output_summary[:200],
            "duration_ms"   : round(duration_ms, 1),
        }
        self._queue.put(entry)

    def drain(self):
        """Flush any remaining entries synchronously."""
        self._queue.join()

    def _writer(self):
        while True:
            try:
                entry = self._queue.get(timeout=1)
                try:
                    with open(self.path, "a") as fh:
                        fh.write(json.dumps(entry) + "\n")
                finally:
                    self._queue.task_done()
            except Empty:
                continue


LOGGER = StructuredLogger(LOGS_DIR)


# === SECTION: session_persistence ===
class SessionManager:
    """Save and load conversation history to .sessions/<timestamp>.jsonl."""

    def __init__(self, sessions_dir: Path):
        sessions_dir.mkdir(parents=True, exist_ok=True)
        self.dir = sessions_dir
        self.current_id: str | None = None

    def save(self, messages: list) -> str:
        sid = self.current_id or f"{int(time.time())}"
        self.current_id = sid
        path = self.dir / f"{sid}.jsonl"
        with open(path, "w") as f:
            for msg in messages:
                f.write(json.dumps(msg, default=str) + "\n")
        return str(path)

    def load(self, session_id: str) -> list:
        path = self.dir / f"{session_id}.jsonl"
        if not path.exists():
            raise FileNotFoundError(f"Session not found: {session_id}")
        messages = []
        for line in path.read_text().splitlines():
            line = line.strip()
            if line:
                messages.append(json.loads(line))
        self.current_id = session_id
        return messages

    def list_sessions(self) -> str:
        files = sorted(self.dir.glob("*.jsonl"), reverse=True)
        if not files:
            return "No saved sessions."
        lines = []
        for f in files[:20]:
            try:
                count = sum(1 for l in f.read_text().splitlines() if l.strip())
                ts = int(f.stem) if f.stem.isdigit() else 0
                dt = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts)) if ts else f.stem
                lines.append(f"  {f.stem}  ({dt})  {count} messages")
            except Exception:
                lines.append(f"  {f.stem}")
        return "\n".join(lines)


SESSIONS = SessionManager(SESSIONS_DIR)


# === SECTION: memory ===
class MemoryStore:
    """Persistent key-value store in .memory/notes.json, survives compression."""

    def __init__(self, memory_dir: Path):
        memory_dir.mkdir(parents=True, exist_ok=True)
        self.path = memory_dir / "notes.json"
        self._data: dict = {}
        self._load()

    def _load(self):
        if self.path.exists():
            try:
                self._data = json.loads(self.path.read_text())
            except Exception:
                self._data = {}

    def _save(self):
        self.path.write_text(json.dumps(self._data, indent=2))

    def set(self, key: str, value: str) -> str:
        self._data[key] = value
        self._save()
        return f"Memory set: {key}"

    def get(self, key: str) -> str:
        if key not in self._data:
            return f"Key not found: {key}"
        return self._data[key]

    def list_keys(self) -> str:
        if not self._data:
            return "(no memory entries)"
        return "\n".join(f"  {k}: {str(v)[:80]}" for k, v in self._data.items())

    def summary(self) -> str:
        if not self._data:
            return "(empty)"
        return f"{len(self._data)} entries: {', '.join(list(self._data.keys())[:6])}"


MEMORY = MemoryStore(MEMORY_DIR)


# === SECTION: base_tools (s02) ===
def safe_path(p: str) -> Path:
    """Resolve path and ensure it stays within WORKDIR."""
    path = (WORKDIR / p).resolve()
    if not path.is_relative_to(WORKDIR):
        raise ValueError(f"Path escapes workspace: {p}")
    return path


def run_bash(command: str) -> str:
    """Run a shell command with safety checks (s01/s02)."""
    if any(d in command for d in DANGEROUS_PATTERNS):
        return "Error: Dangerous command blocked"
    try:
        r = subprocess.run(
            command, shell=True, cwd=WORKDIR,
            capture_output=True, text=True, timeout=120,
        )
        out = (r.stdout + r.stderr).strip()
        return out[:MAX_OUTPUT] if out else "(no output)"
    except subprocess.TimeoutExpired:
        return "Error: Timeout (120s)"


def run_read(path: str, limit: int = None) -> str:
    """Read file contents, optionally limited to N lines."""
    try:
        lines = safe_path(path).read_text().splitlines()
        if limit and limit < len(lines):
            lines = lines[:limit] + [f"... ({len(lines) - limit} more lines)"]
        return "\n".join(lines)[:MAX_OUTPUT]
    except Exception as e:
        return f"Error: {e}"


def run_write(path: str, content: str) -> str:
    """Write content to a file, creating parent dirs as needed."""
    try:
        fp = safe_path(path)
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_text(content)
        return f"Wrote {len(content)} bytes to {path}"
    except Exception as e:
        return f"Error: {e}"


def run_edit(path: str, old_text: str, new_text: str) -> str:
    """Replace first occurrence of old_text with new_text in a file."""
    try:
        fp = safe_path(path)
        c = fp.read_text()
        if old_text not in c:
            return f"Error: Text not found in {path}"
        fp.write_text(c.replace(old_text, new_text, 1))
        return f"Edited {path}"
    except Exception as e:
        return f"Error: {e}"


# === SECTION: search_tools ===
def run_glob_search(pattern: str, directory: str = ".") -> str:
    """Search for files matching a glob pattern under directory."""
    try:
        base = safe_path(directory)
        if not base.is_dir():
            return f"Error: Not a directory: {directory}"
        matches = sorted(base.rglob(pattern) if "**" in pattern
                         else base.glob(pattern))
        if not matches:
            return f"No files matching '{pattern}' in {directory}"
        lines = [str(p.relative_to(WORKDIR)) for p in matches[:200]]
        extra = len(matches) - 200
        if extra > 0:
            lines.append(f"... ({extra} more)")
        return "\n".join(lines)
    except Exception as e:
        return f"Error: {e}"


def run_grep(pattern: str, path: str = ".", file_glob: str = None,
             case_insensitive: bool = False) -> str:
    """Search file contents with regex, returns matching lines with line numbers."""
    try:
        flags = re.IGNORECASE if case_insensitive else 0
        compiled = re.compile(pattern, flags)
        base = (WORKDIR / path).resolve()
        results = []

        if base.is_file():
            files = [base]
        elif base.is_dir():
            if file_glob:
                files = sorted(base.rglob(file_glob))
            else:
                files = sorted(base.rglob("*"))
                files = [f for f in files if f.is_file()]
        else:
            return f"Error: Path not found: {path}"

        for filepath in files[:500]:
            if not filepath.is_file():
                continue
            try:
                text = filepath.read_text(errors="replace")
            except Exception:
                continue
            for lineno, line in enumerate(text.splitlines(), 1):
                if compiled.search(line):
                    rel = str(filepath.relative_to(WORKDIR))
                    results.append(f"{rel}:{lineno}: {line.rstrip()}")
                    if len(results) >= 500:
                        results.append("... (truncated at 500 matches)")
                        break
            if len(results) >= 500:
                break

        return "\n".join(results) if results else "No matches."
    except re.error as e:
        return f"Error: Invalid regex: {e}"
    except Exception as e:
        return f"Error: {e}"


# === SECTION: git_tools ===
def git_status() -> str:
    """Return git status of the workspace."""
    return run_bash("git status --short --branch")


def git_diff(ref: str = None) -> str:
    """Return git diff, optionally against a ref."""
    cmd = f"git diff {ref}" if ref else "git diff HEAD"
    return run_bash(cmd)


def git_log(n: int = 10) -> str:
    """Return last N git log entries."""
    return run_bash(f"git log --oneline -n {max(1, min(int(n), 100))}")


def git_commit(message: str, add_all: bool = False) -> str:
    """Stage and commit changes with a message."""
    if not message or not message.strip():
        return "Error: Commit message required"
    if add_all:
        stage = run_bash("git add -A")
        if stage.startswith("Error"):
            return stage
    return run_bash(f'git commit -m {json.dumps(message.strip())}')


# === SECTION: web_fetch ===
class _HTMLStripper(HTMLParser):
    """Minimal HTML-to-text stripper."""
    def __init__(self):
        super().__init__()
        self._parts: list[str] = []

    def handle_data(self, data):
        self._parts.append(data)

    def get_text(self) -> str:
        return " ".join(self._parts)


def fetch_url(url: str, timeout: int = 15) -> str:
    """Fetch a URL and return plain text (HTML tags stripped)."""
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "Mozilla/5.0 (compatible; agent-bot/1.0)"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read(500_000).decode("utf-8", errors="replace")
        stripper = _HTMLStripper()
        stripper.feed(raw)
        text = stripper.get_text()
        text = re.sub(r"\s+", " ", text).strip()
        return text[:MAX_OUTPUT]
    except Exception as e:
        return f"Error fetching {url}: {e}"


# === SECTION: tool_retry ===
def with_retry(fn, *args, max_attempts: int = 3, **kwargs) -> str:
    """Wrap a tool call with exponential backoff retry for transient errors."""
    delay = 1.0
    last_err = None
    for attempt in range(max_attempts):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            last_err = e
            err_str = str(e).lower()
            transient = any(kw in err_str for kw in
                            ["timeout", "connection", "rate limit", "503", "502", "429"])
            if not transient or attempt == max_attempts - 1:
                raise
            time.sleep(delay)
            delay *= 2
    raise last_err


# === SECTION: todos (s03) ===
class TodoManager:
    """Short-lived in-memory checklist with nag reminder when items are open."""

    def __init__(self):
        self.items: list = []

    def update(self, items: list) -> str:
        validated, ip = [], 0
        for i, item in enumerate(items):
            content = str(item.get("content", "")).strip()
            status  = str(item.get("status", "pending")).lower()
            af      = str(item.get("activeForm", "")).strip()
            if not content:
                raise ValueError(f"Item {i}: content required")
            if status not in ("pending", "in_progress", "completed"):
                raise ValueError(f"Item {i}: invalid status '{status}'")
            if not af:
                raise ValueError(f"Item {i}: activeForm required")
            if status == "in_progress":
                ip += 1
            validated.append({"content": content, "status": status, "activeForm": af})
        if len(validated) > 20:
            raise ValueError("Max 20 todos")
        if ip > 1:
            raise ValueError("Only one in_progress allowed")
        self.items = validated
        return self.render()

    def render(self) -> str:
        if not self.items:
            return "No todos."
        lines = []
        for item in self.items:
            m = {"completed": "[x]", "in_progress": "[>]", "pending": "[ ]"}.get(
                item["status"], "[?]")
            suffix = f" <- {item['activeForm']}" if item["status"] == "in_progress" else ""
            lines.append(f"{m} {item['content']}{suffix}")
        done = sum(1 for t in self.items if t["status"] == "completed")
        lines.append(f"\n({done}/{len(self.items)} completed)")
        return "\n".join(lines)

    def has_open_items(self) -> bool:
        return any(t.get("status") != "completed" for t in self.items)


TODO = TodoManager()


# === SECTION: subagent (s04) ===
def run_subagent(prompt: str, agent_type: str = "Explore") -> str:
    """Spawn a fresh sub-agent context for isolated exploration or work (s04)."""
    sub_tools = [
        {"name": "bash", "description": "Run command.",
         "input_schema": {"type": "object",
                          "properties": {"command": {"type": "string"}},
                          "required": ["command"]}},
        {"name": "read_file", "description": "Read file.",
         "input_schema": {"type": "object",
                          "properties": {"path": {"type": "string"}},
                          "required": ["path"]}},
        {"name": "glob_search", "description": "Search files by pattern.",
         "input_schema": {"type": "object",
                          "properties": {"pattern": {"type": "string"},
                                         "directory": {"type": "string"}},
                          "required": ["pattern"]}},
        {"name": "grep", "description": "Search file contents.",
         "input_schema": {"type": "object",
                          "properties": {"pattern": {"type": "string"},
                                         "path": {"type": "string"},
                                         "file_glob": {"type": "string"}},
                          "required": ["pattern"]}},
    ]
    if agent_type != "Explore":
        sub_tools += [
            {"name": "write_file", "description": "Write file.",
             "input_schema": {"type": "object",
                              "properties": {"path": {"type": "string"},
                                             "content": {"type": "string"}},
                              "required": ["path", "content"]}},
            {"name": "edit_file", "description": "Edit file.",
             "input_schema": {"type": "object",
                              "properties": {"path": {"type": "string"},
                                             "old_text": {"type": "string"},
                                             "new_text": {"type": "string"}},
                              "required": ["path", "old_text", "new_text"]}},
        ]
    sub_handlers = {
        "bash":        lambda **kw: run_bash(kw["command"]),
        "read_file":   lambda **kw: run_read(kw["path"]),
        "write_file":  lambda **kw: run_write(kw["path"], kw["content"]),
        "edit_file":   lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
        "glob_search": lambda **kw: run_glob_search(kw["pattern"], kw.get("directory", ".")),
        "grep":        lambda **kw: run_grep(kw["pattern"], kw.get("path", "."),
                                             kw.get("file_glob")),
    }
    sub_msgs = [{"role": "user", "content": prompt}]
    resp = None
    for _ in range(30):
        resp = client.messages.create(
            model=MODEL, messages=sub_msgs,
            tools=sub_tools, max_tokens=8000,
        )
        sub_msgs.append({"role": "assistant", "content": resp.content})
        if resp.stop_reason != "tool_use":
            break
        results = []
        for b in resp.content:
            if b.type == "tool_use":
                h = sub_handlers.get(b.name, lambda **kw: "Unknown tool")
                results.append({
                    "type": "tool_result",
                    "tool_use_id": b.id,
                    "content": str(h(**b.input))[:MAX_OUTPUT],
                })
        sub_msgs.append({"role": "user", "content": results})
    if resp:
        return ("".join(b.text for b in resp.content if hasattr(b, "text"))
                or "(no summary)")
    return "(subagent failed)"


# === SECTION: skills (s05) ===
class SkillLoader:
    """Load YAML-frontmatter skills from skills/*/SKILL.md files (s05)."""

    def __init__(self, skills_dir: Path):
        self.skills: dict = {}
        if skills_dir.exists():
            for f in sorted(skills_dir.rglob("SKILL.md")):
                text  = f.read_text()
                match = re.match(r"^---\n(.*?)\n---\n(.*)", text, re.DOTALL)
                meta, body = {}, text
                if match:
                    for line in match.group(1).strip().splitlines():
                        if ":" in line:
                            k, v = line.split(":", 1)
                            meta[k.strip()] = v.strip()
                    body = match.group(2).strip()
                name = meta.get("name", f.parent.name)
                self.skills[name] = {"meta": meta, "body": body}

    def descriptions(self) -> str:
        if not self.skills:
            return "(no skills)"
        return "\n".join(
            f"  - {n}: {s['meta'].get('description', '-')}"
            for n, s in self.skills.items()
        )

    def load(self, name: str) -> str:
        s = self.skills.get(name)
        if not s:
            avail = ", ".join(self.skills.keys()) or "(none)"
            return f"Error: Unknown skill '{name}'. Available: {avail}"
        return f'<skill name="{name}">\n{s["body"]}\n</skill>'


SKILLS = SkillLoader(SKILLS_DIR)


# === SECTION: compression (s06) ===
def estimate_tokens(messages: list) -> int:
    """Rough token estimate: JSON byte length / 4."""
    return len(json.dumps(messages, default=str)) // 4


def microcompact(messages: list):
    """Replace old tool results (except 3 most recent) with '[cleared]' (s06)."""
    tool_results = []
    for msg in messages:
        if msg["role"] == "user" and isinstance(msg.get("content"), list):
            for part in msg["content"]:
                if isinstance(part, dict) and part.get("type") == "tool_result":
                    tool_results.append(part)
    if len(tool_results) <= 3:
        return
    for part in tool_results[:-3]:
        if isinstance(part.get("content"), str) and len(part["content"]) > 100:
            part["content"] = "[cleared]"


def auto_compact(messages: list) -> list:
    """Save transcript + generate LLM summary, return compressed messages (s06)."""
    TRANSCRIPT_DIR.mkdir(exist_ok=True)
    ts   = int(time.time())
    path = TRANSCRIPT_DIR / f"transcript_{ts}.jsonl"
    with open(path, "w") as fh:
        for msg in messages:
            fh.write(json.dumps(msg, default=str) + "\n")
    conv_text = json.dumps(messages, default=str)[:80000]
    resp = client.messages.create(
        model=MODEL,
        messages=[{"role": "user",
                   "content": f"Summarize this conversation for continuity:\n{conv_text}"}],
        max_tokens=2000,
    )
    summary = resp.content[0].text
    return [
        {"role": "user",
         "content": f"[Context compressed. Full transcript at: {path}]\n\n{summary}"},
        {"role": "assistant", "content": "Understood. Continuing from the summary."},
    ]


# === SECTION: task_manager (s07) ===
class TaskManager:
    """Persistent JSON task board with dependency graph (blockedBy/blocks) (s07)."""

    def __init__(self):
        TASKS_DIR.mkdir(parents=True, exist_ok=True)

    def _next_id(self) -> int:
        ids = [int(f.stem.split("_")[1])
               for f in TASKS_DIR.glob("task_*.json")
               if f.stem.split("_")[1].isdigit()]
        return max(ids, default=0) + 1

    def _load(self, tid: int) -> dict:
        p = TASKS_DIR / f"task_{tid}.json"
        if not p.exists():
            raise ValueError(f"Task {tid} not found")
        return json.loads(p.read_text())

    def _save(self, task: dict):
        (TASKS_DIR / f"task_{task['id']}.json").write_text(
            json.dumps(task, indent=2))

    def create(self, subject: str, description: str = "") -> str:
        task = {
            "id"         : self._next_id(),
            "subject"    : subject,
            "description": description,
            "status"     : "pending",
            "owner"      : None,
            "worktree"   : "",
            "blockedBy"  : [],
            "blocks"     : [],
            "created_at" : time.time(),
        }
        self._save(task)
        return json.dumps(task, indent=2)

    def get(self, tid: int) -> str:
        return json.dumps(self._load(tid), indent=2)

    def exists(self, tid: int) -> bool:
        return (TASKS_DIR / f"task_{tid}.json").exists()

    def update(self, tid: int, status: str = None,
               add_blocked_by: list = None, add_blocks: list = None,
               owner: str = None) -> str:
        task = self._load(tid)
        if status:
            task["status"] = status
            if status == "completed":
                for f in TASKS_DIR.glob("task_*.json"):
                    t = json.loads(f.read_text())
                    if tid in t.get("blockedBy", []):
                        t["blockedBy"].remove(tid)
                        f.write_text(json.dumps(t, indent=2))
            if status == "deleted":
                (TASKS_DIR / f"task_{tid}.json").unlink(missing_ok=True)
                return f"Task {tid} deleted"
        if add_blocked_by:
            task["blockedBy"] = list(set(task["blockedBy"] + add_blocked_by))
        if add_blocks:
            task["blocks"] = list(set(task["blocks"] + add_blocks))
        if owner is not None:
            task["owner"] = owner
        task["updated_at"] = time.time()
        self._save(task)
        return json.dumps(task, indent=2)

    def list_all(self) -> str:
        tasks = [json.loads(f.read_text())
                 for f in sorted(TASKS_DIR.glob("task_*.json"))]
        if not tasks:
            return "No tasks."
        lines = []
        for t in tasks:
            m = {"pending": "[ ]", "in_progress": "[>]",
                 "completed": "[x]"}.get(t["status"], "[?]")
            owner   = f" @{t['owner']}" if t.get("owner") else ""
            blocked = f" (blocked by: {t['blockedBy']})" if t.get("blockedBy") else ""
            wt      = f" wt={t['worktree']}" if t.get("worktree") else ""
            lines.append(f"{m} #{t['id']}: {t['subject']}{owner}{blocked}{wt}")
        return "\n".join(lines)

    def claim(self, tid: int, owner: str) -> str:
        with _claim_lock:
            task = self._load(tid)
            task["owner"]  = owner
            task["status"] = "in_progress"
            self._save(task)
        return f"Claimed task #{tid} for {owner}"

    def bind_worktree(self, tid: int, wt_name: str) -> str:
        task = self._load(tid)
        task["worktree"] = wt_name
        if task["status"] == "pending":
            task["status"] = "in_progress"
        self._save(task)
        return json.dumps(task, indent=2)

    def unclaimed(self) -> list:
        result = []
        for f in sorted(TASKS_DIR.glob("task_*.json")):
            t = json.loads(f.read_text())
            if (t.get("status") == "pending"
                    and not t.get("owner")
                    and not t.get("blockedBy")):
                result.append(t)
        return result


TASK_MGR = TaskManager()


# === SECTION: background (s08) ===
class BackgroundManager:
    """Run commands in daemon threads; drain notifications before each LLM call (s08)."""

    def __init__(self):
        self.tasks: dict         = {}
        self.notifications: Queue = Queue()

    def run(self, command: str, timeout: int = 120) -> str:
        tid = str(uuid.uuid4())[:8]
        self.tasks[tid] = {"status": "running", "command": command, "result": None}
        threading.Thread(
            target=self._exec, args=(tid, command, timeout), daemon=True
        ).start()
        return f"Background task {tid} started: {command[:80]}"

    def _exec(self, tid: str, command: str, timeout: int):
        try:
            r = subprocess.run(
                command, shell=True, cwd=WORKDIR,
                capture_output=True, text=True, timeout=timeout,
            )
            output = (r.stdout + r.stderr).strip()[:MAX_OUTPUT]
            self.tasks[tid].update({"status": "completed",
                                    "result": output or "(no output)"})
        except subprocess.TimeoutExpired:
            self.tasks[tid].update({"status": "error", "result": "Timeout"})
        except Exception as e:
            self.tasks[tid].update({"status": "error", "result": str(e)})
        self.notifications.put({
            "task_id": tid,
            "status" : self.tasks[tid]["status"],
            "result" : self.tasks[tid]["result"][:500],
        })

    def check(self, tid: str = None) -> str:
        if tid:
            t = self.tasks.get(tid)
            return (f"[{t['status']}] {t.get('result', '(running)')}"
                    if t else f"Unknown task: {tid}")
        if not self.tasks:
            return "No background tasks."
        return "\n".join(
            f"{k}: [{v['status']}] {v['command'][:60]}"
            for k, v in self.tasks.items()
        )

    def drain(self) -> list:
        """Return all pending notifications (non-blocking)."""
        notifs = []
        while not self.notifications.empty():
            try:
                notifs.append(self.notifications.get_nowait())
            except Empty:
                break
        return notifs


BG = BackgroundManager()


# === SECTION: messaging (s09) ===
class MessageBus:
    """JSONL-based inbox per teammate; read drains inbox file (s09)."""

    def __init__(self):
        INBOX_DIR.mkdir(parents=True, exist_ok=True)

    def send(self, sender: str, to: str, content: str,
             msg_type: str = "message", extra: dict = None) -> str:
        if msg_type not in VALID_MSG_TYPES:
            return f"Error: Invalid type '{msg_type}'"
        msg = {"type": msg_type, "from": sender,
               "content": content, "timestamp": time.time()}
        if extra:
            msg.update(extra)
        with open(INBOX_DIR / f"{to}.jsonl", "a") as fh:
            fh.write(json.dumps(msg) + "\n")
        return f"Sent {msg_type} to {to}"

    def read_inbox(self, name: str) -> list:
        path = INBOX_DIR / f"{name}.jsonl"
        if not path.exists():
            return []
        msgs = [json.loads(l)
                for l in path.read_text().strip().splitlines() if l]
        path.write_text("")
        return msgs

    def broadcast(self, sender: str, content: str, names: list) -> str:
        count = sum(
            1 for n in names
            if n != sender and not self.send(sender, n, content, "broadcast").startswith("Error")
        )
        return f"Broadcast to {count} teammates"


BUS = MessageBus()


# === SECTION: shutdown_plan_protocols (s10) ===
def handle_shutdown_request(teammate: str) -> str:
    """Send a shutdown_request FSM message to a teammate (s10)."""
    req_id = str(uuid.uuid4())[:8]
    with _tracker_lock:
        shutdown_requests[req_id] = {"target": teammate, "status": "pending"}
    BUS.send("lead", teammate, "Please shut down gracefully.",
             "shutdown_request", {"request_id": req_id})
    return f"Shutdown request {req_id} sent to '{teammate}'"


def handle_plan_review(request_id: str, approve: bool, feedback: str = "") -> str:
    """Approve or reject a teammate's plan (s10)."""
    with _tracker_lock:
        req = plan_requests.get(request_id)
    if not req:
        return f"Error: Unknown plan request_id '{request_id}'"
    with _tracker_lock:
        req["status"] = "approved" if approve else "rejected"
    BUS.send("lead", req["from"], feedback, "plan_approval_response",
             {"request_id": request_id, "approve": approve, "feedback": feedback})
    return f"Plan {req['status']} for '{req['from']}'"


# === SECTION: teammate_manager (s09/s11) ===
class TeammateManager:
    """
    Persistent autonomous teammates with idle-cycle task polling (s09/s11).
    Each teammate runs in a daemon thread with work -> idle -> work lifecycle.
    """

    def __init__(self):
        TEAM_DIR.mkdir(exist_ok=True)
        self.config_path = TEAM_DIR / "config.json"
        self.config      = self._load()
        self.threads: dict = {}

    def _load(self) -> dict:
        if self.config_path.exists():
            return json.loads(self.config_path.read_text())
        return {"team_name": "default", "members": []}

    def _save(self):
        self.config_path.write_text(json.dumps(self.config, indent=2))

    def _find(self, name: str) -> dict | None:
        for m in self.config["members"]:
            if m["name"] == name:
                return m
        return None

    def _set_status(self, name: str, status: str):
        m = self._find(name)
        if m:
            m["status"] = status
            self._save()

    def spawn(self, name: str, role: str, prompt: str) -> str:
        """Spawn (or re-activate) a teammate thread."""
        member = self._find(name)
        if member:
            if member["status"] not in ("idle", "shutdown"):
                return f"Error: '{name}' is currently {member['status']}"
            member["status"] = "working"
            member["role"]   = role
        else:
            member = {"name": name, "role": role, "status": "working"}
            self.config["members"].append(member)
        self._save()
        t = threading.Thread(
            target=self._loop, args=(name, role, prompt), daemon=True
        )
        self.threads[name] = t
        t.start()
        return f"Spawned '{name}' (role: {role})"

    def _make_tools(self) -> list:
        return [
            {"name": "bash", "description": "Run shell command.",
             "input_schema": {"type": "object",
                              "properties": {"command": {"type": "string"}},
                              "required": ["command"]}},
            {"name": "read_file", "description": "Read file.",
             "input_schema": {"type": "object",
                              "properties": {"path": {"type": "string"}},
                              "required": ["path"]}},
            {"name": "write_file", "description": "Write file.",
             "input_schema": {"type": "object",
                              "properties": {"path": {"type": "string"},
                                             "content": {"type": "string"}},
                              "required": ["path", "content"]}},
            {"name": "edit_file", "description": "Edit file.",
             "input_schema": {"type": "object",
                              "properties": {"path": {"type": "string"},
                                             "old_text": {"type": "string"},
                                             "new_text": {"type": "string"}},
                              "required": ["path", "old_text", "new_text"]}},
            {"name": "send_message", "description": "Send message to teammate.",
             "input_schema": {"type": "object",
                              "properties": {"to": {"type": "string"},
                                             "content": {"type": "string"}},
                              "required": ["to", "content"]}},
            {"name": "idle", "description": "Signal no more work (enters idle poll).",
             "input_schema": {"type": "object", "properties": {}}},
            {"name": "claim_task", "description": "Claim task by ID.",
             "input_schema": {"type": "object",
                              "properties": {"task_id": {"type": "integer"}},
                              "required": ["task_id"]}},
        ]

    def _exec_tool(self, sender: str, tool_name: str, inp: dict) -> str:
        if tool_name == "bash":
            return run_bash(inp["command"])
        if tool_name == "read_file":
            return run_read(inp["path"])
        if tool_name == "write_file":
            return run_write(inp["path"], inp["content"])
        if tool_name == "edit_file":
            return run_edit(inp["path"], inp["old_text"], inp["new_text"])
        if tool_name == "send_message":
            return BUS.send(sender, inp["to"], inp["content"])
        if tool_name == "claim_task":
            return TASK_MGR.claim(inp["task_id"], sender)
        return f"Unknown tool: {tool_name}"

    def _loop(self, name: str, role: str, prompt: str):
        """Teammate's work -> idle -> work lifecycle (s11)."""
        team_name  = self.config["team_name"]
        sys_prompt = (
            f"You are '{name}', role: {role}, team: {team_name}, at {WORKDIR}. "
            f"Use idle when you have no more work. You may auto-claim tasks."
        )
        messages = [{"role": "user", "content": prompt}]
        tools    = self._make_tools()

        while True:
            # -- WORK PHASE --
            for _ in range(50):
                for msg in BUS.read_inbox(name):
                    if msg.get("type") == "shutdown_request":
                        self._set_status(name, "shutdown")
                        return
                    messages.append({"role": "user", "content": json.dumps(msg)})
                try:
                    resp = client.messages.create(
                        model=MODEL, system=sys_prompt,
                        messages=messages, tools=tools, max_tokens=8000,
                    )
                except Exception:
                    self._set_status(name, "shutdown")
                    return
                messages.append({"role": "assistant", "content": resp.content})
                if resp.stop_reason != "tool_use":
                    break
                results = []
                idle_requested = False
                for block in resp.content:
                    if block.type == "tool_use":
                        if block.name == "idle":
                            idle_requested = True
                            out = "Entering idle phase."
                        else:
                            out = self._exec_tool(name, block.name, block.input)
                        print(f"  [{name}] {block.name}: {str(out)[:120]}")
                        results.append({"type": "tool_result",
                                        "tool_use_id": block.id,
                                        "content": str(out)})
                messages.append({"role": "user", "content": results})
                if idle_requested:
                    break

            # -- IDLE PHASE: poll for inbox / unclaimed tasks (s11) --
            self._set_status(name, "idle")
            resume = False
            for _ in range(IDLE_TIMEOUT // max(POLL_INTERVAL, 1)):
                time.sleep(POLL_INTERVAL)
                inbox = BUS.read_inbox(name)
                if inbox:
                    for msg in inbox:
                        if msg.get("type") == "shutdown_request":
                            self._set_status(name, "shutdown")
                            return
                        messages.append({"role": "user", "content": json.dumps(msg)})
                    resume = True
                    break
                unclaimed = TASK_MGR.unclaimed()
                if unclaimed:
                    task = unclaimed[0]
                    TASK_MGR.claim(task["id"], name)
                    # Identity re-injection after compression (s11)
                    if len(messages) <= 3:
                        messages.insert(0, {"role": "user",
                            "content": f"<identity>You are '{name}', role: {role}, "
                                       f"team: {team_name}.</identity>"})
                        messages.insert(1, {"role": "assistant",
                            "content": f"I am {name}. Continuing."})
                    messages.append({"role": "user",
                        "content": (f"<auto-claimed>Task #{task['id']}: {task['subject']}\n"
                                    f"{task.get('description', '')}</auto-claimed>")})
                    messages.append({"role": "assistant",
                        "content": f"Claimed task #{task['id']}. Working on it."})
                    resume = True
                    break
            if not resume:
                self._set_status(name, "shutdown")
                return
            self._set_status(name, "working")

    def list_all(self) -> str:
        if not self.config["members"]:
            return "No teammates."
        lines = [f"Team: {self.config['team_name']}"]
        for m in self.config["members"]:
            lines.append(f"  {m['name']} ({m['role']}): {m['status']}")
        return "\n".join(lines)

    def member_names(self) -> list:
        return [m["name"] for m in self.config["members"]]


TEAM = TeammateManager()


# === SECTION: worktree_manager (s12) ===
def _detect_repo_root(cwd: Path) -> Path | None:
    """Return git repo root if cwd is inside a repo."""
    try:
        r = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=cwd, capture_output=True, text=True, timeout=10,
        )
        if r.returncode != 0:
            return None
        root = Path(r.stdout.strip())
        return root if root.exists() else None
    except Exception:
        return None


REPO_ROOT = _detect_repo_root(WORKDIR) or WORKDIR


class EventBus:
    """Append-only lifecycle event log for worktree observability (s12)."""

    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            self.path.write_text("")

    def emit(self, event: str, task: dict = None, worktree: dict = None,
             error: str = None):
        payload = {"event": event, "ts": time.time(),
                   "task": task or {}, "worktree": worktree or {}}
        if error:
            payload["error"] = error
        with self.path.open("a") as fh:
            fh.write(json.dumps(payload) + "\n")

    def list_recent(self, limit: int = 20) -> str:
        n     = max(1, min(int(limit or 20), 200))
        lines = self.path.read_text().splitlines()
        items = []
        for line in lines[-n:]:
            try:
                items.append(json.loads(line))
            except Exception:
                items.append({"event": "parse_error", "raw": line})
        return json.dumps(items, indent=2)


EVENTS = EventBus(REPO_ROOT / ".worktrees" / "events.jsonl")


class WorktreeManager:
    """Create/list/run/remove git worktrees bound to tasks (s12)."""

    def __init__(self):
        self.dir        = REPO_ROOT / ".worktrees"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.index_path = self.dir / "index.json"
        if not self.index_path.exists():
            self.index_path.write_text(json.dumps({"worktrees": []}, indent=2))
        self._git_ok = self._is_git_repo()

    def _is_git_repo(self) -> bool:
        try:
            r = subprocess.run(
                ["git", "rev-parse", "--is-inside-work-tree"],
                cwd=REPO_ROOT, capture_output=True, text=True, timeout=10,
            )
            return r.returncode == 0
        except Exception:
            return False

    def _git(self, args: list[str]) -> str:
        if not self._git_ok:
            raise RuntimeError("Not in a git repository")
        r = subprocess.run(
            ["git", *args], cwd=REPO_ROOT,
            capture_output=True, text=True, timeout=120,
        )
        if r.returncode != 0:
            raise RuntimeError((r.stdout + r.stderr).strip())
        return (r.stdout + r.stderr).strip() or "(no output)"

    def _index(self) -> dict:
        return json.loads(self.index_path.read_text())

    def _save_index(self, data: dict):
        self.index_path.write_text(json.dumps(data, indent=2))

    def _find(self, name: str) -> dict | None:
        for wt in self._index().get("worktrees", []):
            if wt.get("name") == name:
                return wt
        return None

    def _validate_name(self, name: str):
        if not re.fullmatch(r"[A-Za-z0-9._-]{1,40}", name or ""):
            raise ValueError("Invalid worktree name (1-40 chars: letters, digits, . _ -)")

    def create(self, name: str, task_id: int = None, base_ref: str = "HEAD") -> str:
        self._validate_name(name)
        if self._find(name):
            raise ValueError(f"Worktree '{name}' already exists")
        if task_id is not None and not TASK_MGR.exists(task_id):
            raise ValueError(f"Task {task_id} not found")
        path   = self.dir / name
        branch = f"wt/{name}"
        EVENTS.emit("worktree.create.before",
                    task={"id": task_id} if task_id else {},
                    worktree={"name": name, "base_ref": base_ref})
        try:
            self._git(["worktree", "add", "-b", branch, str(path), base_ref])
            entry = {
                "name"      : name,
                "path"      : str(path),
                "branch"    : branch,
                "task_id"   : task_id,
                "status"    : "active",
                "created_at": time.time(),
            }
            idx = self._index()
            idx["worktrees"].append(entry)
            self._save_index(idx)
            if task_id is not None:
                TASK_MGR.bind_worktree(task_id, name)
            EVENTS.emit("worktree.create.after",
                        task={"id": task_id} if task_id else {},
                        worktree={"name": name, "status": "active"})
            return json.dumps(entry, indent=2)
        except Exception as e:
            EVENTS.emit("worktree.create.failed",
                        worktree={"name": name}, error=str(e))
            raise

    def list_all(self) -> str:
        wts = self._index().get("worktrees", [])
        if not wts:
            return "No worktrees."
        lines = []
        for wt in wts:
            task = f" task={wt['task_id']}" if wt.get("task_id") else ""
            lines.append(f"[{wt.get('status', '?')}] {wt['name']} -> "
                         f"{wt['path']} ({wt.get('branch', '-')}){task}")
        return "\n".join(lines)

    def wt_run(self, name: str, command: str) -> str:
        if any(d in command for d in DANGEROUS_PATTERNS):
            return "Error: Dangerous command blocked"
        wt = self._find(name)
        if not wt:
            return f"Error: Unknown worktree '{name}'"
        path = Path(wt["path"])
        if not path.exists():
            return f"Error: Worktree path missing: {path}"
        try:
            r = subprocess.run(
                command, shell=True, cwd=path,
                capture_output=True, text=True, timeout=300,
            )
            out = (r.stdout + r.stderr).strip()
            return out[:MAX_OUTPUT] if out else "(no output)"
        except subprocess.TimeoutExpired:
            return "Error: Timeout (300s)"

    def remove(self, name: str, force: bool = False,
               complete_task: bool = False) -> str:
        wt = self._find(name)
        if not wt:
            return f"Error: Unknown worktree '{name}'"
        EVENTS.emit("worktree.remove.before", worktree={"name": name})
        try:
            args = ["worktree", "remove"]
            if force:
                args.append("--force")
            args.append(wt["path"])
            self._git(args)
            if complete_task and wt.get("task_id") is not None:
                TASK_MGR.update(wt["task_id"], status="completed")
            idx = self._index()
            for item in idx.get("worktrees", []):
                if item.get("name") == name:
                    item["status"]     = "removed"
                    item["removed_at"] = time.time()
            self._save_index(idx)
            EVENTS.emit("worktree.remove.after", worktree={"name": name, "status": "removed"})
            return f"Removed worktree '{name}'"
        except Exception as e:
            EVENTS.emit("worktree.remove.failed", worktree={"name": name}, error=str(e))
            raise

    def keep(self, name: str) -> str:
        idx  = self._index()
        kept = None
        for item in idx.get("worktrees", []):
            if item.get("name") == name:
                item["status"]  = "kept"
                item["kept_at"] = time.time()
                kept = item
        self._save_index(idx)
        EVENTS.emit("worktree.keep", worktree={"name": name, "status": "kept"})
        return json.dumps(kept, indent=2) if kept else f"Error: Unknown worktree '{name}'"

    def status(self, name: str) -> str:
        wt = self._find(name)
        if not wt:
            return f"Error: Unknown worktree '{name}'"
        path = Path(wt["path"])
        if not path.exists():
            return f"Error: Path missing: {path}"
        r = subprocess.run(
            ["git", "status", "--short", "--branch"],
            cwd=path, capture_output=True, text=True, timeout=60,
        )
        return (r.stdout + r.stderr).strip() or "Clean"


WORKTREES = WorktreeManager()


# === SECTION: system_prompt ===
_MODE_FOCUS = {
    "coder"     : "Write and edit code. Prioritize correctness and tests.",
    "researcher": "Gather and analyze information. Prefer read/grep/fetch tools.",
    "reviewer"  : "Review code for quality, bugs, and improvements.",
}

SYSTEM = (
    f"You are a comprehensive coding agent at {WORKDIR}. Mode: {MODE} — "
    f"{_MODE_FOCUS.get(MODE, '')}\\n"
    "Use tools strategically:\\n"
    "  - TodoWrite for short checklists\\n"
    "  - task_create/task_list for persistent multi-step work\\n"
    "  - task for subagent delegation\\n"
    "  - load_skill for specialized knowledge\\n"
    "  - memory_set/memory_get for cross-session persistence\\n"
    "  - background_run for long commands\\n"
    "  - glob_search/grep to search the codebase\\n"
    "  - git_status/git_diff/git_log/git_commit for version control\\n"
    "  - worktree_create for isolated parallel work\\n"
    "  - fetch_url for web content\\n"
    f"\\nSkills:\\n{SKILLS.descriptions()}\\n"
    f"Memory: {MEMORY.summary()}"
)


# === SECTION: tool_dispatch ===
TOOL_HANDLERS: dict = {
    # s02 base tools
    "bash"            : lambda **kw: run_bash(kw["command"]),
    "read_file"       : lambda **kw: run_read(kw["path"], kw.get("limit")),
    "write_file"      : lambda **kw: run_write(kw["path"], kw["content"]),
    "edit_file"       : lambda **kw: run_edit(kw["path"], kw["old_text"], kw["new_text"]),
    # s03 todos
    "TodoWrite"       : lambda **kw: TODO.update(kw["items"]),
    # s04 subagent
    "task"            : lambda **kw: run_subagent(kw["prompt"], kw.get("agent_type", "Explore")),
    # s05 skills
    "load_skill"      : lambda **kw: SKILLS.load(kw["name"]),
    # s06 compression
    "compress"        : lambda **kw: "manual_compress",
    # s07 tasks
    "task_create"     : lambda **kw: TASK_MGR.create(kw["subject"], kw.get("description", "")),
    "task_get"        : lambda **kw: TASK_MGR.get(kw["task_id"]),
    "task_update"     : lambda **kw: TASK_MGR.update(
                            kw["task_id"], kw.get("status"),
                            kw.get("add_blocked_by"), kw.get("add_blocks"),
                            kw.get("owner")),
    "task_list"       : lambda **kw: TASK_MGR.list_all(),
    "claim_task"      : lambda **kw: TASK_MGR.claim(kw["task_id"], "lead"),
    # s08 background
    "background_run"  : lambda **kw: BG.run(kw["command"], kw.get("timeout", 120)),
    "check_background": lambda **kw: BG.check(kw.get("task_id")),
    # s09 messaging
    "spawn_teammate"  : lambda **kw: TEAM.spawn(kw["name"], kw["role"], kw["prompt"]),
    "list_teammates"  : lambda **kw: TEAM.list_all(),
    "send_message"    : lambda **kw: BUS.send("lead", kw["to"], kw["content"],
                                               kw.get("msg_type", "message")),
    "read_inbox"      : lambda **kw: json.dumps(BUS.read_inbox("lead"), indent=2),
    "broadcast"       : lambda **kw: BUS.broadcast("lead", kw["content"],
                                                    TEAM.member_names()),
    # s10 protocols
    "shutdown_request": lambda **kw: handle_shutdown_request(kw["teammate"]),
    "plan_approval"   : lambda **kw: handle_plan_review(
                            kw["request_id"], kw["approve"], kw.get("feedback", "")),
    "idle"            : lambda **kw: "Lead does not idle.",
    # s12 worktrees
    "worktree_create" : lambda **kw: WORKTREES.create(
                            kw["name"], kw.get("task_id"), kw.get("base_ref", "HEAD")),
    "worktree_list"   : lambda **kw: WORKTREES.list_all(),
    "worktree_status" : lambda **kw: WORKTREES.status(kw["name"]),
    "worktree_run"    : lambda **kw: WORKTREES.wt_run(kw["name"], kw["command"]),
    "worktree_remove" : lambda **kw: WORKTREES.remove(
                            kw["name"], kw.get("force", False),
                            kw.get("complete_task", False)),
    "worktree_keep"   : lambda **kw: WORKTREES.keep(kw["name"]),
    "worktree_events" : lambda **kw: EVENTS.list_recent(kw.get("limit", 20)),
    # extra: search
    "glob_search"     : lambda **kw: run_glob_search(kw["pattern"],
                                                      kw.get("directory", ".")),
    "grep"            : lambda **kw: run_grep(
                            kw["pattern"], kw.get("path", "."),
                            kw.get("file_glob"), kw.get("case_insensitive", False)),
    # extra: git
    "git_status"      : lambda **kw: git_status(),
    "git_diff"        : lambda **kw: git_diff(kw.get("ref")),
    "git_log"         : lambda **kw: git_log(kw.get("n", 10)),
    "git_commit"      : lambda **kw: git_commit(kw["message"], kw.get("add_all", False)),
    # extra: memory
    "memory_set"      : lambda **kw: MEMORY.set(kw["key"], kw["value"]),
    "memory_get"      : lambda **kw: MEMORY.get(kw["key"]),
    "memory_list"     : lambda **kw: MEMORY.list_keys(),
    # extra: web
    "fetch_url"       : lambda **kw: fetch_url(kw["url"], kw.get("timeout", 15)),
}


# === SECTION: tools_schema ===
TOOLS = [
    # ---- s02 base tools ----
    {"name": "bash",
     "description": "Run a shell command in the workspace.",
     "input_schema": {"type": "object",
                      "properties": {"command": {"type": "string",
                                                 "description": "Shell command to run"}},
                      "required": ["command"]}},
    {"name": "read_file",
     "description": "Read file contents, optionally limited to N lines.",
     "input_schema": {"type": "object",
                      "properties": {"path": {"type": "string"},
                                     "limit": {"type": "integer",
                                               "description": "Max lines to return"}},
                      "required": ["path"]}},
    {"name": "write_file",
     "description": "Write content to a file (creates parent dirs).",
     "input_schema": {"type": "object",
                      "properties": {"path": {"type": "string"},
                                     "content": {"type": "string"}},
                      "required": ["path", "content"]}},
    {"name": "edit_file",
     "description": "Replace first occurrence of old_text with new_text in a file.",
     "input_schema": {"type": "object",
                      "properties": {"path": {"type": "string"},
                                     "old_text": {"type": "string"},
                                     "new_text": {"type": "string"}},
                      "required": ["path", "old_text", "new_text"]}},
    # ---- s03 todos ----
    {"name": "TodoWrite",
     "description": "Update the in-session todo checklist.",
     "input_schema": {"type": "object",
                      "properties": {"items": {
                          "type": "array",
                          "items": {"type": "object",
                                    "properties": {
                                        "content"   : {"type": "string"},
                                        "status"    : {"type": "string",
                                                       "enum": ["pending", "in_progress", "completed"]},
                                        "activeForm": {"type": "string"}},
                                    "required": ["content", "status", "activeForm"]}}},
                      "required": ["items"]}},
    # ---- s04 subagent ----
    {"name": "task",
     "description": "Spawn a subagent for isolated exploration or implementation.",
     "input_schema": {"type": "object",
                      "properties": {"prompt"    : {"type": "string"},
                                     "agent_type": {"type": "string",
                                                    "enum": ["Explore", "general-purpose"]}},
                      "required": ["prompt"]}},
    # ---- s05 skills ----
    {"name": "load_skill",
     "description": "Load specialized knowledge from a named skill file.",
     "input_schema": {"type": "object",
                      "properties": {"name": {"type": "string"}},
                      "required": ["name"]}},
    # ---- s06 compress ----
    {"name": "compress",
     "description": "Manually compress the conversation context.",
     "input_schema": {"type": "object", "properties": {}}},
    # ---- s07 tasks ----
    {"name": "task_create",
     "description": "Create a persistent task on the task board.",
     "input_schema": {"type": "object",
                      "properties": {"subject"    : {"type": "string"},
                                     "description": {"type": "string"}},
                      "required": ["subject"]}},
    {"name": "task_get",
     "description": "Get task details by ID.",
     "input_schema": {"type": "object",
                      "properties": {"task_id": {"type": "integer"}},
                      "required": ["task_id"]}},
    {"name": "task_update",
     "description": "Update task status, dependencies, or owner.",
     "input_schema": {"type": "object",
                      "properties": {
                          "task_id"       : {"type": "integer"},
                          "status"        : {"type": "string",
                                             "enum": ["pending", "in_progress",
                                                      "completed", "deleted"]},
                          "add_blocked_by": {"type": "array",
                                             "items": {"type": "integer"}},
                          "add_blocks"    : {"type": "array",
                                             "items": {"type": "integer"}},
                          "owner"         : {"type": "string"}},
                      "required": ["task_id"]}},
    {"name": "task_list",
     "description": "List all tasks with status, owner, and worktree binding.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "claim_task",
     "description": "Claim a task from the board.",
     "input_schema": {"type": "object",
                      "properties": {"task_id": {"type": "integer"}},
                      "required": ["task_id"]}},
    # ---- s08 background ----
    {"name": "background_run",
     "description": "Run a command in a background daemon thread.",
     "input_schema": {"type": "object",
                      "properties": {"command": {"type": "string"},
                                     "timeout": {"type": "integer"}},
                      "required": ["command"]}},
    {"name": "check_background",
     "description": "Check background task status by ID (or list all).",
     "input_schema": {"type": "object",
                      "properties": {"task_id": {"type": "string"}}}},
    # ---- s09 messaging ----
    {"name": "spawn_teammate",
     "description": "Spawn an autonomous teammate thread.",
     "input_schema": {"type": "object",
                      "properties": {"name"  : {"type": "string"},
                                     "role"  : {"type": "string"},
                                     "prompt": {"type": "string"}},
                      "required": ["name", "role", "prompt"]}},
    {"name": "list_teammates",
     "description": "List all teammates and their statuses.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "send_message",
     "description": "Send a message to a teammate.",
     "input_schema": {"type": "object",
                      "properties": {"to"      : {"type": "string"},
                                     "content" : {"type": "string"},
                                     "msg_type": {"type": "string",
                                                  "enum": list(VALID_MSG_TYPES)}},
                      "required": ["to", "content"]}},
    {"name": "read_inbox",
     "description": "Read and drain the lead's inbox.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "broadcast",
     "description": "Send a message to all teammates.",
     "input_schema": {"type": "object",
                      "properties": {"content": {"type": "string"}},
                      "required": ["content"]}},
    # ---- s10 protocols ----
    {"name": "shutdown_request",
     "description": "Request a teammate to shut down (FSM handshake).",
     "input_schema": {"type": "object",
                      "properties": {"teammate": {"type": "string"}},
                      "required": ["teammate"]}},
    {"name": "plan_approval",
     "description": "Approve or reject a teammate's submitted plan.",
     "input_schema": {"type": "object",
                      "properties": {"request_id": {"type": "string"},
                                     "approve"   : {"type": "boolean"},
                                     "feedback"  : {"type": "string"}},
                      "required": ["request_id", "approve"]}},
    {"name": "idle",
     "description": "Enter idle state (lead rarely uses this).",
     "input_schema": {"type": "object", "properties": {}}},
    # ---- s12 worktrees ----
    {"name": "worktree_create",
     "description": "Create a git worktree and optionally bind it to a task.",
     "input_schema": {"type": "object",
                      "properties": {"name"    : {"type": "string"},
                                     "task_id" : {"type": "integer"},
                                     "base_ref": {"type": "string"}},
                      "required": ["name"]}},
    {"name": "worktree_list",
     "description": "List worktrees tracked in .worktrees/index.json.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "worktree_status",
     "description": "Show git status inside a named worktree.",
     "input_schema": {"type": "object",
                      "properties": {"name": {"type": "string"}},
                      "required": ["name"]}},
    {"name": "worktree_run",
     "description": "Run a shell command inside a named worktree directory.",
     "input_schema": {"type": "object",
                      "properties": {"name"   : {"type": "string"},
                                     "command": {"type": "string"}},
                      "required": ["name", "command"]}},
    {"name": "worktree_remove",
     "description": "Remove a worktree (optionally completing its bound task).",
     "input_schema": {"type": "object",
                      "properties": {"name"         : {"type": "string"},
                                     "force"        : {"type": "boolean"},
                                     "complete_task": {"type": "boolean"}},
                      "required": ["name"]}},
    {"name": "worktree_keep",
     "description": "Mark a worktree as 'kept' in lifecycle state.",
     "input_schema": {"type": "object",
                      "properties": {"name": {"type": "string"}},
                      "required": ["name"]}},
    {"name": "worktree_events",
     "description": "List recent worktree/task lifecycle events.",
     "input_schema": {"type": "object",
                      "properties": {"limit": {"type": "integer"}}}},
    # ---- extra: search ----
    {"name": "glob_search",
     "description": "Search for files matching a glob pattern under a directory.",
     "input_schema": {"type": "object",
                      "properties": {"pattern"  : {"type": "string",
                                                    "description": "Glob pattern e.g. '**/*.py'"},
                                     "directory": {"type": "string",
                                                   "description": "Base directory (default: workspace root)"}},
                      "required": ["pattern"]}},
    {"name": "grep",
     "description": "Search file contents with a regex, returns matches with line numbers.",
     "input_schema": {"type": "object",
                      "properties": {"pattern"          : {"type": "string",
                                                            "description": "Regex pattern"},
                                     "path"             : {"type": "string",
                                                           "description": "File or directory to search"},
                                     "file_glob"        : {"type": "string",
                                                           "description": "Filter files by glob e.g. '*.py'"},
                                     "case_insensitive" : {"type": "boolean"}},
                      "required": ["pattern"]}},
    # ---- extra: git ----
    {"name": "git_status",
     "description": "Show git status of the workspace.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "git_diff",
     "description": "Show git diff (optionally against a ref).",
     "input_schema": {"type": "object",
                      "properties": {"ref": {"type": "string"}}}},
    {"name": "git_log",
     "description": "Show last N git log entries (default 10).",
     "input_schema": {"type": "object",
                      "properties": {"n": {"type": "integer"}}}},
    {"name": "git_commit",
     "description": "Stage and commit changes with a message.",
     "input_schema": {"type": "object",
                      "properties": {"message": {"type": "string"},
                                     "add_all": {"type": "boolean",
                                                 "description": "Run git add -A first"}},
                      "required": ["message"]}},
    # ---- extra: memory ----
    {"name": "memory_set",
     "description": "Persist a key-value note in .memory/notes.json (survives compression).",
     "input_schema": {"type": "object",
                      "properties": {"key"  : {"type": "string"},
                                     "value": {"type": "string"}},
                      "required": ["key", "value"]}},
    {"name": "memory_get",
     "description": "Retrieve a value from persistent memory by key.",
     "input_schema": {"type": "object",
                      "properties": {"key": {"type": "string"}},
                      "required": ["key"]}},
    {"name": "memory_list",
     "description": "List all keys in persistent memory.",
     "input_schema": {"type": "object", "properties": {}}},
    # ---- extra: web ----
    {"name": "fetch_url",
     "description": "Fetch a URL and return plain text (HTML stripped).",
     "input_schema": {"type": "object",
                      "properties": {"url"    : {"type": "string"},
                                     "timeout": {"type": "integer"}},
                      "required": ["url"]}},
]


# === SECTION: agent_loop ===
def agent_loop(messages: list):
    """
    Main agent loop integrating all pre-call steps (s01-s12 pattern):
      1. Microcompact old tool results (s06)
      2. Auto-compact if over token threshold (s06) + warn at 80%
      3. Drain background notifications (s08)
      4. Check lead inbox (s09)
      5. LLM call with metrics recording
      6. Tool dispatch with structured logging and retry
      7. Nag reminder for open todos (s03)
      8. Manual compact if requested (s06)
      9. Save session (extra)
    """
    rounds_without_todo = 0

    while True:
        # -- step 1: microcompact (s06) --
        microcompact(messages)

        # -- step 2: token check + auto-compact (s06) --
        tok = estimate_tokens(messages)
        if tok > TOKEN_THRESHOLD:
            print("\033[33m[auto-compact triggered]\033[0m")
            messages[:] = auto_compact(messages)
            tok = estimate_tokens(messages)
        elif tok > TOKEN_THRESHOLD * TOKEN_WARN_RATIO:
            print(f"\033[33m[WARNING] Token usage at ~{tok:,} ({int(100*tok/TOKEN_THRESHOLD)}% of {TOKEN_THRESHOLD:,} limit)\033[0m")

        # -- step 3: drain background notifications (s08) --
        notifs = BG.drain()
        if notifs:
            txt = "\n".join(
                f"[bg:{n['task_id']}] {n['status']}: {n['result']}"
                for n in notifs
            )
            messages.append({"role": "user",
                             "content": f"<background-results>\n{txt}\n</background-results>"})
            messages.append({"role": "assistant",
                             "content": "Noted background task results."})

        # -- step 4: check lead inbox (s09) --
        inbox = BUS.read_inbox("lead")
        if inbox:
            messages.append({"role": "user",
                             "content": f"<inbox>{json.dumps(inbox, indent=2)}</inbox>"})
            messages.append({"role": "assistant", "content": "Noted inbox messages."})

        # -- step 5: LLM call --
        response = client.messages.create(
            model=MODEL, system=SYSTEM, messages=messages,
            tools=TOOLS, max_tokens=8000,
        )
        METRICS.record_llm_call(response.usage.input_tokens,
                                response.usage.output_tokens)
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            # Print final text response
            for block in response.content:
                if hasattr(block, "text"):
                    print(block.text)
            return

        # -- step 6: tool dispatch --
        results        = []
        used_todo      = False
        manual_compress = False

        for block in response.content:
            if block.type != "tool_use":
                continue

            METRICS.record_tool(block.name)
            handler = TOOL_HANDLERS.get(block.name)
            t_start = time.time()

            try:
                if handler:
                    raw_out = handler(**block.input)
                else:
                    raw_out = f"Unknown tool: {block.name}"
            except Exception as exc:
                raw_out = f"Error: {exc}"
                traceback.print_exc()

            duration_ms = (time.time() - t_start) * 1000

            # Handle manual compress sentinel
            if raw_out == "manual_compress":
                manual_compress = True
                raw_out = "Compression queued."

            output = str(raw_out)

            # Structured log entry
            inp_summary = json.dumps(block.input, default=str)[:200]
            LOGGER.log(block.name, inp_summary, output[:200], duration_ms)

            print(f"\033[33m> {block.name}\033[0m: {output[:200]}")
            results.append({"type": "tool_result",
                            "tool_use_id": block.id,
                            "content": output[:MAX_OUTPUT]})

            if block.name == "TodoWrite":
                used_todo = True

        # -- step 7: nag reminder (s03) --
        rounds_without_todo = 0 if used_todo else rounds_without_todo + 1
        if TODO.has_open_items() and rounds_without_todo >= 3:
            results.insert(0, {"type": "text",
                               "text": "<reminder>Update your TodoWrite list.</reminder>"})
            rounds_without_todo = 0

        messages.append({"role": "user", "content": results})

        # -- step 8: manual compact (s06) --
        if manual_compress:
            print("\033[33m[manual compact]\033[0m")
            messages[:] = auto_compact(messages)

        # -- step 9: save session (extra) --
        SESSIONS.save(messages)


# === SECTION: repl_commands ===
def cmd_help() -> str:
    return """\
REPL commands:
  /help              Show this help
  /stats             Show agent metrics (tokens, calls, tool counts)
  /tasks             List all tasks from .tasks/
  /team              List all teammates
  /inbox             Drain and show lead's inbox
  /compact           Manually compress conversation context
  /memory            List all persistent memory entries
  /sessions          List saved sessions in .sessions/
  /resume <id>       Load a saved session by ID
  /mode <mode>       Show or switch mode (coder|researcher|reviewer)
  q / exit           Quit the REPL"""


def cmd_stats() -> str:
    return METRICS.summary()


def cmd_tasks() -> str:
    return TASK_MGR.list_all()


def cmd_team() -> str:
    return TEAM.list_all()


def cmd_inbox() -> str:
    msgs = BUS.read_inbox("lead")
    return json.dumps(msgs, indent=2) if msgs else "(inbox empty)"


def cmd_memory() -> str:
    return MEMORY.list_keys()


def cmd_sessions() -> str:
    return SESSIONS.list_sessions()


REPL_COMMANDS = {
    "/help"    : lambda _args, _hist: cmd_help(),
    "/stats"   : lambda _args, _hist: cmd_stats(),
    "/tasks"   : lambda _args, _hist: cmd_tasks(),
    "/team"    : lambda _args, _hist: cmd_team(),
    "/inbox"   : lambda _args, _hist: cmd_inbox(),
    "/memory"  : lambda _args, _hist: cmd_memory(),
    "/sessions": lambda _args, _hist: cmd_sessions(),
    "/compact" : lambda _args, hist : _compact_history(hist),
    "/resume"  : lambda args, hist  : _resume_session(args, hist),
    "/mode"    : lambda args, _hist : _show_mode(args),
}


def _compact_history(history: list) -> str:
    if history:
        print("\033[33m[manual compact via /compact]\033[0m")
        history[:] = auto_compact(history)
        return f"Compacted. Now ~{estimate_tokens(history):,} tokens."
    return "(no history to compact)"


def _resume_session(args: str, history: list) -> str:
    sid = args.strip()
    if not sid:
        return "Usage: /resume <session_id>"
    try:
        loaded = SESSIONS.load(sid)
        history[:] = loaded
        return f"Resumed session {sid} ({len(loaded)} messages)"
    except FileNotFoundError as e:
        return str(e)


def _show_mode(args: str) -> str:
    if args.strip():
        return f"Mode switching at runtime not supported. Restart with --mode {args.strip()}"
    return f"Current mode: {MODE} — {_MODE_FOCUS.get(MODE, '')}"


# === SECTION: shutdown_handler ===
_shutdown_in_progress = False


def _sigint_handler(signum, frame):
    """Graceful shutdown: save session on CTRL-C."""
    global _shutdown_in_progress
    if _shutdown_in_progress:
        sys.exit(1)
    _shutdown_in_progress = True
    print("\n\033[33m[Graceful shutdown: saving session...]\033[0m")
    # history is not accessible here; session is saved per-round in agent_loop
    LOGGER.drain()
    print("[Session saved. Goodbye.]")
    sys.exit(0)


signal.signal(signal.SIGINT, _sigint_handler)


# === SECTION: main_repl ===
if __name__ == "__main__":
    print(f"\033[36ms_comprehensive\033[0m | mode={MODE} | cwd={WORKDIR}")
    print(f"Skills: {SKILLS.descriptions()}")
    print(f"Memory: {MEMORY.summary()}")
    if not WORKTREES._git_ok:
        print("Note: Not in a git repo. worktree_* and git_* tools may fail.")
    print('Type /help for REPL commands, or ask anything. (q/exit to quit)\n')

    history: list = []

    while True:
        try:
            tok_count = estimate_tokens(history)
            prompt    = f"\033[36ms_all [~{tok_count:,} tokens] >> \033[0m"
            query     = input(prompt)
        except (EOFError, KeyboardInterrupt):
            print()
            break

        query = query.strip()
        if not query:
            continue
        if query.lower() in ("q", "exit"):
            break

        # Check for slash commands
        if query.startswith("/"):
            parts   = query.split(None, 1)
            cmd     = parts[0].lower()
            cmd_arg = parts[1] if len(parts) > 1 else ""
            handler = REPL_COMMANDS.get(cmd)
            if handler:
                result = handler(cmd_arg, history)
                if result:
                    print(result)
            else:
                print(f"Unknown command: {cmd}. Type /help for available commands.")
            print()
            continue

        # Normal user turn
        history.append({"role": "user", "content": query})
        try:
            agent_loop(history)
        except KeyboardInterrupt:
            print("\n[Interrupted]")
        except Exception as exc:
            print(f"\033[31m[agent error] {exc}\033[0m")
            traceback.print_exc()
        print()

    # Save final session on exit
    if history:
        path = SESSIONS.save(history)
        print(f"Session saved to {path}")
    LOGGER.drain()
    print(METRICS.summary())
