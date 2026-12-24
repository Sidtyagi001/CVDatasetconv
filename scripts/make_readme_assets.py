"""Render the README visuals with the Brave browser installed on this machine.

Dev-only helper (not needed to use CVDatasetconv). Requirements:

* Brave browser (pass ``--brave PATH`` or set ``BRAVE_PATH`` if it is not found
  in the usual install location).
* ``pip install playwright`` in the Python environment used to run this script.
  No Playwright browser download is needed: Playwright drives the installed
  Brave executable.

Usage::

    python scripts/make_readme_assets.py

Writes ``docs/assets/banner.png``, ``docs/assets/terminal-demo.png`` and
``docs/assets/workflow.png``. The terminal image is built from the real CLI
output produced from the synthetic sample folders, captured into a temporary
directory so the repository itself is not modified.
"""

from __future__ import annotations

import argparse
import html
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = ROOT / "docs" / "assets"

# (extra CLI arguments, expected exit code, command shown in the terminal)
TERMINAL_SESSIONS: list[tuple[list[str], int, str]] = [
    (
        ["samples/labelme", "--from", "labelme", "--to", "voc", "-o", "demo_out/labelme-to-voc"],
        0,
        "python -m cvdatasetconv convert samples/labelme --from labelme --to voc -o demo_out/labelme-to-voc",
    ),
    (
        ["samples/coco", "--from", "coco", "--to", "labelme", "-o", "demo_out/strict", "--strict"],
        1,
        "python -m cvdatasetconv convert samples/coco --from coco --to labelme -o demo_out/strict --strict",
    ),
    (
        ["samples/voc", "--from", "voc", "--to", "yolo", "-o", "demo_out/voc-to-yolo"],
        0,
        "python -m cvdatasetconv convert samples/voc --from voc --to yolo -o demo_out/voc-to-yolo",
    ),
]


def find_brave(explicit: str | None) -> Path:
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    if os.environ.get("BRAVE_PATH"):
        candidates.append(os.environ["BRAVE_PATH"])
    if os.name == "nt":
        for root in (
            os.environ.get("PROGRAMFILES"),
            os.environ.get("PROGRAMFILES(X86)"),
            os.environ.get("LOCALAPPDATA"),
        ):
            if root:
                candidates.append(
                    os.path.join(root, "BraveSoftware", "Brave-Browser", "Application", "brave.exe")
                )
    elif sys.platform == "darwin":
        candidates.append("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser")
    else:
        candidates.extend(
            [
                "/usr/bin/brave-browser",
                "/usr/bin/brave-browser-stable",
                "/usr/bin/brave",
                "/snap/bin/brave",
            ]
        )
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate)
    raise SystemExit("Brave browser was not found. Pass --brave PATH or set BRAVE_PATH.")


def _capture_terminal_sessions() -> list[tuple[str, list[str], int]]:
    """Run the real CLI on copies of the samples and return its output."""
    sessions: list[tuple[str, list[str], int]] = []
    with tempfile.TemporaryDirectory(prefix="cvconv-assets-") as temp:
        work = Path(temp)
        for name in ("labelme", "coco", "voc"):
            shutil.copytree(ROOT / "samples" / name, work / "samples" / name)
        env = os.environ.copy()
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env["PYTHONIOENCODING"] = "utf-8"
        for args, expected_exit, shown_command in TERMINAL_SESSIONS:
            proc = subprocess.run(
                [sys.executable, "-m", "cvdatasetconv", "convert", *args],
                cwd=work,
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=120,
            )
            output = (proc.stdout or "") + (proc.stderr or "")
            lines = [line.rstrip() for line in output.replace("\r\n", "\n").split("\n") if line.strip()]
            if proc.returncode != expected_exit:
                raise SystemExit(
                    f"unexpected exit code {proc.returncode} for {shown_command}; output:\n{output}"
                )
            sessions.append((shown_command, lines, proc.returncode))
    return sessions


def _line_class(line: str) -> str:
    if line.startswith("error:"):
        return "error"
    if line.lstrip().startswith("- "):
        return "error-detail"
    if line.startswith("Converted "):
        return "ok-title"
    if line.startswith("YOLO task:"):
        return "task"
    if line.startswith("Verified:"):
        return "verified"
    if line == "Losses reported: none":
        return "verified"
    if line.startswith("Losses reported:"):
        return "warn"
    if line.startswith("  See the report"):
        return "muted"
    if line.startswith("  ") and ":" in line:
        return "warn-detail"
    if line.startswith("Notes:"):
        return "notes"
    if line.startswith("Report:"):
        return "path"
    return ""


def terminal_html(sessions: list[tuple[str, list[str], int]]) -> str:
    blocks: list[str] = []
    for command, lines, exit_code in sessions:
        output = "\n".join(
            f'<div class="line {_line_class(line)}">{html.escape(line)}</div>' for line in lines
        )
        exit_class = "ok" if exit_code == 0 else "bad"
        blocks.append(
            f"""
      <div class="session">
        <span class="exit {exit_class}">exit {exit_code}</span>
        <div class="line cmdline"><span class="prompt">$</span><span class="cmd">{html.escape(command)}</span></div>
        {output}
      </div>"""
        )
    body = "".join(blocks)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CVDatasetconv terminal demo</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; }}
  body {{ background: #050914; }}
  .stage {{
    width: 1440px; height: 780px; padding: 38px 50px 24px; overflow: hidden;
    display: flex; flex-direction: column;
    background:
      radial-gradient(820px 460px at 0% 0%, rgba(37, 99, 235, .30), transparent 62%),
      radial-gradient(820px 500px at 100% 100%, rgba(16, 185, 129, .18), transparent 62%),
      linear-gradient(135deg, #070c1a, #090f20 55%, #060a15);
    font-family: 'Segoe UI', 'Segoe UI Variable Display', system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .window {{
    width: 100%; border-radius: 18px; overflow: hidden;
    border: 1px solid rgba(148, 163, 184, .22);
    background: #080d17;
    box-shadow: 0 36px 90px rgba(0, 0, 0, .62), inset 0 1px 0 rgba(255, 255, 255, .05);
  }}
  .titlebar {{
    position: relative; height: 46px; display: flex; align-items: center; padding: 0 20px;
    background: linear-gradient(#151c2c, #101726);
    border-bottom: 1px solid rgba(148, 163, 184, .16);
  }}
  .dots {{ display: flex; gap: 8px; }}
  .dots span {{ width: 12px; height: 12px; border-radius: 50%; display: block; }}
  .dots .r {{ background: #ff5f57; }}
  .dots .y {{ background: #febc2e; }}
  .dots .g {{ background: #28c840; }}
  .window-title {{
    position: absolute; left: 0; right: 0; text-align: center;
    font-size: 13.5px; font-weight: 600; letter-spacing: .2px; color: #9fb0c9;
  }}
  .window-tag {{ margin-left: auto; font-size: 12px; color: #64748b; letter-spacing: .2px; }}
  .terminal {{
    padding: 20px 28px 24px; color: #c9d1d9;
    background: linear-gradient(180deg, #0a0f1a, #080c15);
    font-family: 'Cascadia Code', 'Cascadia Mono', Consolas, 'Courier New', monospace;
    font-size: 16px; line-height: 25.5px;
  }}
  .session {{ position: relative; }}
  .session + .session {{
    margin-top: 16px; padding-top: 15px; border-top: 1px dashed rgba(148, 163, 184, .15);
  }}
  .line {{ white-space: pre; overflow: hidden; text-overflow: ellipsis; }}
  .prompt {{ color: #34d399; font-weight: 700; margin-right: 9px; }}
  .cmd {{ color: #f8fafc; }}
  .exit {{
    position: absolute; right: 0; top: 2px; padding: 1px 9px; border-radius: 999px;
    font-size: 11.5px; line-height: 18px; font-weight: 700; letter-spacing: .3px;
  }}
  .exit.ok {{ color: #6ee7b7; background: rgba(52, 211, 153, .10); border: 1px solid rgba(52, 211, 153, .28); }}
  .exit.bad {{ color: #fca5a5; background: rgba(248, 113, 113, .10); border: 1px solid rgba(248, 113, 113, .28); }}
  .ok-title {{ color: #f0f6fc; font-weight: 700; }}
  .task {{ color: #79c0ff; font-weight: 600; }}
  .verified {{ color: #7ee787; }}
  .warn {{ color: #fbbf24; font-weight: 700; }}
  .warn-detail {{ color: #fcd34d; }}
  .muted {{ color: #8b949e; }}
  .notes {{ color: #79c0ff; font-weight: 700; }}
  .path {{ color: #79c0ff; }}
  .error {{ color: #ff7b72; font-weight: 700; }}
  .error-detail {{ color: #ffa198; }}
  .caption {{
    margin-top: 13px; display: flex; justify-content: space-between; align-items: center;
    padding: 0 4px; font-size: 12.5px; color: #7c8ea9;
  }}
  .caption b {{ color: #a9b9d0; font-weight: 600; }}
</style></head>
<body>
  <div class="stage">
    <div class="window">
      <div class="titlebar">
        <div class="dots"><span class="r"></span><span class="y"></span><span class="g"></span></div>
        <div class="window-title">CVDatasetconv — verified conversions from the command line</div>
        <div class="window-tag">synthetic samples · live CLI output</div>
      </div>
      <div class="terminal">{body}
      </div>
    </div>
    <div class="caption">
      <span><b>Illustrative terminal rendering</b> of the actual output from the bundled synthetic samples.</span>
      <span>Paths shown relative to the project root · report written only when verification passes</span>
    </div>
  </div>
</body></html>
"""


def banner_html() -> str:
    return """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CVDatasetconv banner</title>
<style>
  * { box-sizing: border-box; }
  html, body { margin: 0; padding: 0; }
  body { background: #050914; }
  .banner {
    position: relative; width: 1280px; height: 640px; overflow: hidden; color: #f8fafc;
    background:
      radial-gradient(900px 520px at 6% -12%, rgba(37, 99, 235, .42), transparent 62%),
      radial-gradient(860px 560px at 104% 112%, rgba(16, 185, 129, .28), transparent 62%),
      linear-gradient(135deg, #070c1a 0%, #0a1124 52%, #060a15 100%);
    font-family: 'Segoe UI', 'Segoe UI Variable Display', system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
  }
  .grid {
    position: absolute; inset: 0;
    background-image:
      linear-gradient(rgba(148, 163, 184, .075) 1px, transparent 1px),
      linear-gradient(90deg, rgba(148, 163, 184, .075) 1px, transparent 1px);
    background-size: 46px 46px;
    -webkit-mask-image: radial-gradient(ellipse 88% 76% at 50% 45%, #000 28%, transparent 78%);
    mask-image: radial-gradient(ellipse 88% 76% at 50% 45%, #000 28%, transparent 78%);
  }
  .glow { position: absolute; border-radius: 999px; filter: blur(95px); opacity: .75; }
  .g1 { width: 460px; height: 460px; left: -150px; top: -190px; background: rgba(59, 130, 246, .55); }
  .g2 { width: 520px; height: 520px; right: -180px; bottom: -260px; background: rgba(16, 185, 129, .36); }
  .g3 { width: 320px; height: 320px; right: 16%; top: -170px; background: rgba(139, 92, 246, .35); }
  .content {
    position: relative; z-index: 2; display: grid; grid-template-columns: 1fr 408px;
    gap: 54px; align-items: center; padding: 0 70px; height: 604px;
  }
  .eyebrow {
    display: inline-flex; align-items: center; gap: 10px; padding: 8px 14px; margin-bottom: 20px;
    border: 1px solid rgba(147, 197, 253, .26); background: rgba(15, 23, 42, .55); border-radius: 999px;
    font-size: 12.5px; font-weight: 700; letter-spacing: 1.6px; color: #bfdbfe;
  }
  .pulse {
    width: 8px; height: 8px; border-radius: 50%; background: #34d399;
    box-shadow: 0 0 0 4px rgba(52, 211, 153, .16), 0 0 14px rgba(52, 211, 153, .9);
  }
  h1 {
    margin: 0; font-size: 88px; line-height: .98; font-weight: 800; letter-spacing: -3px;
    background: linear-gradient(98deg, #ffffff 12%, #dbeafe 52%, #86efac 104%);
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }
  .tagline {
    margin: 20px 0 0; font-size: 27px; line-height: 1.38; font-weight: 500;
    color: #cbd5e1; letter-spacing: -.2px;
  }
  .tagline b { font-weight: 700; }
  .c-labelme { color: #f9a8d4; }
  .c-coco { color: #fcd34d; }
  .c-yolo { color: #93c5fd; }
  .c-voc { color: #6ee7b7; }
  .chips { display: flex; align-items: center; gap: 8px; margin-top: 24px; }
  .chip {
    display: inline-flex; align-items: center; gap: 8px; padding: 8px 13px; border-radius: 10px;
    border: 1px solid rgba(148, 163, 184, .2); background: rgba(15, 23, 42, .62);
    font-size: 14.5px; font-weight: 600; color: #e2e8f0;
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .04);
  }
  .chip i { width: 7px; height: 7px; border-radius: 50%; display: block; }
  .i-labelme { background: #f472b6; }
  .i-coco { background: #fbbf24; }
  .i-yolo { background: #60a5fa; }
  .i-voc { background: #34d399; }
  .chip-note { margin-left: 6px; font-size: 13px; font-weight: 600; color: #7f91ac; }
  .cmd {
    margin-top: 24px; display: block; width: fit-content; max-width: 100%;
    padding: 13px 18px; border-radius: 12px; border: 1px solid rgba(148, 163, 184, .2);
    background: rgba(2, 6, 17, .78);
    box-shadow: inset 0 1px 0 rgba(255, 255, 255, .04), 0 12px 30px rgba(0, 0, 0, .28);
    font-family: 'Cascadia Code', 'Cascadia Mono', Consolas, 'Courier New', monospace;
    font-size: 15.5px; color: #e2e8f0; white-space: pre;
  }
  .cmd .prompt { color: #34d399; font-weight: 700; margin-right: 10px; }
  .cmd .flag { color: #93c5fd; }
  .meta {
    display: flex; align-items: center; gap: 12px; margin-top: 20px;
    font-size: 13.5px; font-weight: 600; letter-spacing: .2px; color: #94a3b8;
  }
  .meta .sep { width: 4px; height: 4px; border-radius: 50%; background: #475569; }
  .right { position: relative; }
  .card {
    position: relative; border-radius: 22px; padding: 23px 23px 17px;
    background: linear-gradient(158deg, rgba(19, 30, 55, .95), rgba(8, 13, 27, .97));
    border: 1px solid rgba(125, 211, 252, .24);
    box-shadow: 0 32px 80px rgba(0, 0, 0, .58), inset 0 1px 0 rgba(255, 255, 255, .08);
  }
  .card-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 14px; }
  .file {
    display: inline-flex; align-items: center; gap: 8px;
    font-family: 'Cascadia Code', 'Cascadia Mono', Consolas, monospace; font-size: 13.5px; color: #cbd5e1;
  }
  .file svg { width: 16px; height: 16px; stroke: #7dd3fc; fill: none; stroke-width: 1.8; }
  .verified-pill {
    display: inline-flex; align-items: center; gap: 5px; padding: 5px 10px; border-radius: 999px;
    background: rgba(52, 211, 153, .12); border: 1px solid rgba(52, 211, 153, .35);
    color: #6ee7b7; font-size: 11px; font-weight: 800; letter-spacing: 1.1px;
  }
  .rows { display: flex; flex-direction: column; }
  .row {
    display: flex; justify-content: space-between; align-items: baseline; padding: 10px 0;
    border-bottom: 1px solid rgba(148, 163, 184, .12); font-size: 14.5px; color: #94a3b8;
  }
  .row b {
    font-family: 'Cascadia Code', 'Cascadia Mono', Consolas, monospace;
    font-size: 15px; font-weight: 700; color: #f8fafc; letter-spacing: -.1px;
  }
  .row b em { font-style: normal; color: #64748b; padding: 0 3px; }
  .row b.green { color: #6ee7b7; }
  .loss-box {
    margin-top: 16px; border-radius: 14px; padding: 13px 14px 14px;
    background: rgba(251, 191, 36, .055); border: 1px solid rgba(251, 191, 36, .19);
  }
  .loss-title {
    display: flex; justify-content: space-between; margin-bottom: 10px;
    font-size: 11px; font-weight: 800; letter-spacing: 1.3px; color: #fcd34d;
  }
  .loss-title span { font-family: Consolas, monospace; font-size: 12px; color: #fde68a; }
  .loss-pills { display: flex; flex-wrap: wrap; gap: 7px; }
  .pill {
    display: inline-flex; align-items: center; gap: 6px; padding: 5px 9px; border-radius: 8px;
    font-family: 'Cascadia Code', 'Cascadia Mono', Consolas, monospace; font-size: 11.5px;
    font-weight: 600; white-space: nowrap;
  }
  .pill b { font-weight: 800; }
  .pill.amber { background: rgba(251, 191, 36, .1); border: 1px solid rgba(251, 191, 36, .26); color: #fcd34d; }
  .pill.sky { background: rgba(56, 189, 248, .1); border: 1px solid rgba(56, 189, 248, .24); color: #7dd3fc; }
  .card-foot { display: flex; align-items: center; gap: 8px; margin-top: 15px; font-size: 12.5px; color: #8b9bb4; }
  .dotg { width: 7px; height: 7px; border-radius: 50%; background: #34d399; box-shadow: 0 0 10px rgba(52, 211, 153, .8); }
  .badge-float {
    position: absolute; z-index: 3; right: 14px; top: -19px; display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 12px 7px 8px; border-radius: 999px; background: rgba(6, 12, 26, .95);
    border: 1px solid rgba(52, 211, 153, .35); color: #a7f3d0; font-size: 12px; font-weight: 700;
    box-shadow: 0 16px 40px rgba(0, 0, 0, .45);
  }
  .badge-float .tick {
    width: 18px; height: 18px; border-radius: 50%; background: rgba(52, 211, 153, .16);
    color: #34d399; display: inline-flex; align-items: center; justify-content: center;
    font-size: 10px; font-weight: 900;
  }
  .github {
    position: absolute; left: 70px; bottom: 22px; z-index: 2; display: flex; align-items: center; gap: 9px;
    font-size: 13.5px; color: #8193ad; font-weight: 500;
  }
  .github svg { width: 16px; height: 16px; fill: #8193ad; }
</style></head>
<body>
  <div class="banner">
    <div class="glow g1"></div><div class="glow g2"></div><div class="glow g3"></div>
    <div class="grid"></div>
    <div class="content">
      <div class="left">
        <div class="eyebrow"><span class="pulse"></span>OPEN SOURCE · MIT · PYTHON 3.10+</div>
        <h1>CVDatasetconv</h1>
        <p class="tagline">Convert <b class="c-labelme">LabelMe</b>, <b class="c-coco">COCO</b>, <b class="c-yolo">YOLO</b> &amp; <b class="c-voc">Pascal VOC</b> annotations — verified, loss-aware, and never silent.</p>
        <div class="chips">
          <span class="chip"><i class="i-labelme"></i>LabelMe</span>
          <span class="chip"><i class="i-coco"></i>COCO</span>
          <span class="chip"><i class="i-yolo"></i>YOLO</span>
          <span class="chip"><i class="i-voc"></i>Pascal VOC</span>
          <span class="chip-note">12 directed conversions</span>
        </div>
        <div class="cmd"><span class="prompt">$</span>python -m cvdatasetconv convert data/ <span class="flag">--from</span> labelme <span class="flag">--to</span> voc</div>
        <div class="meta"><span>0 runtime dependencies</span><span class="sep"></span><span>37 passing tests</span><span class="sep"></span><span>0.001 px verification</span></div>
      </div>
      <div class="right">
        <div class="badge-float"><span class="tick">✓</span>re-read &amp; checked before publish</div>
        <div class="card">
          <div class="card-head">
            <span class="file">
              <svg viewBox="0 0 24 24" stroke-linecap="round" stroke-linejoin="round"><path d="M7 3h7l4 4v14H7z"/><path d="M14 3v4h4"/></svg>
              conversion-report.json
            </span>
            <span class="verified-pill">✓ VERIFIED</span>
          </div>
          <div class="rows">
            <div class="row"><span>shapes</span><b>4 <em>→</em> 4</b></div>
            <div class="row"><span>images checked</span><b>3</b></div>
            <div class="row"><span>coordinate values</span><b>16</b></div>
            <div class="row"><span>max delta</span><b class="green">0.000 px</b></div>
          </div>
          <div class="loss-box">
            <div class="loss-title">LOSSES REPORTED <span>5</span></div>
            <div class="loss-pills">
              <span class="pill amber">polygon_to_box <b>×2</b></span>
              <span class="pill sky">rounded_coordinates <b>×3</b></span>
            </div>
          </div>
          <div class="card-foot"><span class="dotg"></span>staging verified · published atomically</div>
        </div>
      </div>
    </div>
    <div class="github">
      <svg viewBox="0 0 16 16"><path d="M8 0C3.58 0 0 3.58 0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-.01 1.93-.01 2.2 0 .21.15.46.55.38A8.01 8.01 0 0 0 16 8c0-4.42-3.58-8-8-8z"/></svg>
      github.com/Sidtyagi001/CVDatasetconv
    </div>
  </div>
</body></html>
"""


def workflow_html() -> str:
    steps = [
        (
            "s1",
            "01",
            "Read &amp; validate",
            "Source is opened read-only. Boxes, polygons, labels and declared image sizes are validated up front.",
            '<path d="M7 3h7l4 4v14H7z"/><path d="M14 3v4h4"/><path d="M9.5 13l2 2 3.5-4"/>',
        ),
        (
            "s2",
            "02",
            "Plan &amp; write staging",
            "The writer builds loss-aware expected geometry and records every loss before anything is published.",
            '<path d="M12 3l9 5-9 5-9-5 9-5z"/><path d="M3 12l9 5 9-5"/><path d="M3 16l9 5 9-5"/>',
        ),
        (
            "s3",
            "03",
            "Re-read output",
            "The target format&#39;s own reader parses the staging folder from scratch, not just in-memory data.",
            '<path d="M20 11a8 8 0 0 0-14.9-4"/><path d="M4 4v4h4"/><path d="M4 13a8 8 0 0 0 14.9 4"/><path d="M20 20v-4h-4"/>',
        ),
        (
            "s4",
            "04",
            "Verify",
            "Images, categories, shape counts, geometry kinds and every coordinate (within 0.001 px) must match.",
            '<path d="M12 3l8 3v6c0 5-3.5 8-8 9-4.5-1-8-4-8-9V6l8-3z"/><path d="M8.5 12l2.5 2.5 4.5-5"/>',
        ),
        (
            "s5",
            "05",
            "Publish atomically",
            "Only then are the report and output renamed into place. Strict losses or mismatches leave nothing behind.",
            '<rect x="5" y="10" width="14" height="10" rx="2"/><path d="M8 10V7a4 4 0 0 1 8 0v3"/><circle cx="12" cy="15" r="1.3"/>',
        ),
    ]
    cards: list[str] = []
    for index, (css, num, title, body, icon) in enumerate(steps):
        if index:
            cards.append(
                '<div class="arrow"><svg viewBox="0 0 24 24"><path d="M5 12h14M13 6l6 6-6 6"/></svg></div>'
            )
        cards.append(
            f"""
        <div class="step {css}">
          <div class="step-top">
            <div class="icon"><svg viewBox="0 0 24 24">{icon}</svg></div>
            <span class="num">{num}</span>
          </div>
          <h3>{title}</h3>
          <p>{body}</p>
        </div>"""
        )
    steps_html = "".join(cards)
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>CVDatasetconv workflow</title>
<style>
  * {{ box-sizing: border-box; }}
  html, body {{ margin: 0; padding: 0; }}
  body {{ background: #050914; }}
  .flow {{
    position: relative; width: 1280px; height: 600px; overflow: hidden; padding: 46px 56px 42px;
    display: flex; flex-direction: column; justify-content: center; color: #f8fafc;
    background:
      radial-gradient(820px 430px at 0% 0%, rgba(37, 99, 235, .30), transparent 62%),
      radial-gradient(780px 460px at 100% 100%, rgba(16, 185, 129, .20), transparent 62%),
      linear-gradient(135deg, #070c1a, #090f20 55%, #060a15);
    font-family: 'Segoe UI', 'Segoe UI Variable Display', system-ui, -apple-system, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  .grid {{
    position: absolute; inset: 0;
    background-image:
      linear-gradient(rgba(148, 163, 184, .06) 1px, transparent 1px),
      linear-gradient(90deg, rgba(148, 163, 184, .06) 1px, transparent 1px);
    background-size: 46px 46px;
    -webkit-mask-image: radial-gradient(ellipse 90% 80% at 50% 50%, #000 30%, transparent 80%);
    mask-image: radial-gradient(ellipse 90% 80% at 50% 50%, #000 30%, transparent 80%);
  }}
  .head {{ position: relative; z-index: 2; display: flex; align-items: flex-end; justify-content: space-between; gap: 40px; }}
  .eyebrow {{ font-size: 12px; font-weight: 800; letter-spacing: 2px; color: #7dd3fc; margin-bottom: 9px; }}
  h2 {{
    margin: 0; font-size: 36px; line-height: 1.12; font-weight: 800; letter-spacing: -1px;
    background: linear-gradient(96deg, #ffffff, #bfdbfe 68%, #86efac);
    -webkit-background-clip: text; background-clip: text; color: transparent;
  }}
  .sub {{ margin: 9px 0 0; font-size: 16px; color: #94a3b8; font-weight: 500; }}
  .legend {{ display: flex; gap: 18px; align-items: center; font-size: 12.5px; color: #9fb0c9; padding-bottom: 3px; white-space: nowrap; }}
  .legend span {{ display: inline-flex; align-items: center; }}
  .ld {{ display: inline-block; width: 7px; height: 7px; border-radius: 50%; margin-right: 7px; }}
  .ld1 {{ background: #60a5fa; box-shadow: 0 0 9px rgba(96, 165, 250, .8); }}
  .ld2 {{ background: #a78bfa; box-shadow: 0 0 9px rgba(167, 139, 250, .8); }}
  .ld3 {{ background: #34d399; box-shadow: 0 0 9px rgba(52, 211, 153, .8); }}
  .steps {{ position: relative; z-index: 2; display: flex; align-items: stretch; margin-top: 28px; }}
  .step {{
    flex: 1; position: relative; padding: 16px 15px 15px; border-radius: 16px; overflow: hidden;
    background: linear-gradient(160deg, rgba(20, 32, 58, .88), rgba(9, 15, 30, .92));
    border: 1px solid rgba(148, 163, 184, .17);
    box-shadow: 0 16px 36px rgba(0, 0, 0, .32), inset 0 1px 0 rgba(255, 255, 255, .045);
    min-height: 244px;
  }}
  .step::before {{ content: ""; position: absolute; left: 0; right: 0; top: 0; height: 3px; background: linear-gradient(90deg, var(--c1), var(--c2)); opacity: .92; }}
  .s1 {{ --c1: #60a5fa; --c2: #38bdf8; --icon: #93c5fd; --soft: rgba(59, 130, 246, .14); --line: rgba(96, 165, 250, .28); }}
  .s2 {{ --c1: #a78bfa; --c2: #818cf8; --icon: #c4b5fd; --soft: rgba(139, 92, 246, .14); --line: rgba(167, 139, 250, .28); }}
  .s3 {{ --c1: #22d3ee; --c2: #38bdf8; --icon: #67e8f9; --soft: rgba(34, 211, 238, .12); --line: rgba(34, 211, 238, .26); }}
  .s4 {{ --c1: #34d399; --c2: #10b981; --icon: #6ee7b7; --soft: rgba(52, 211, 153, .12); --line: rgba(52, 211, 153, .28); }}
  .s5 {{ --c1: #fbbf24; --c2: #f59e0b; --icon: #fcd34d; --soft: rgba(251, 191, 36, .12); --line: rgba(251, 191, 36, .28); }}
  .step-top {{ display: flex; align-items: center; justify-content: space-between; margin-bottom: 15px; }}
  .icon {{
    width: 38px; height: 38px; border-radius: 11px; display: flex; align-items: center; justify-content: center;
    background: var(--soft); border: 1px solid var(--line);
  }}
  .icon svg {{ width: 20px; height: 20px; fill: none; stroke: var(--icon); stroke-width: 1.9; stroke-linecap: round; stroke-linejoin: round; }}
  .num {{ font-family: 'Cascadia Code', 'Cascadia Mono', Consolas, monospace; font-size: 12px; font-weight: 700; letter-spacing: 1px; color: #56657f; }}
  h3 {{ margin: 0 0 8px; font-size: 16.5px; line-height: 1.22; font-weight: 700; letter-spacing: -.1px; color: #f1f5f9; }}
  .step p {{ margin: 0; font-size: 13.5px; line-height: 1.5; color: #94a3b8; font-weight: 400; }}
  .arrow {{ width: 27px; flex: none; display: flex; align-items: center; justify-content: center; color: #4b5d78; }}
  .arrow svg {{ width: 17px; height: 17px; fill: none; stroke: currentColor; stroke-width: 2; stroke-linecap: round; stroke-linejoin: round; }}
  .outcomes {{ position: relative; z-index: 2; display: flex; gap: 14px; margin-top: 22px; }}
  .outcome {{ flex: 1; display: flex; align-items: center; gap: 11px; padding: 11px 15px; border-radius: 12px; font-size: 13.5px; line-height: 1.35; font-weight: 500; }}
  .outcome b {{ font-weight: 700; white-space: nowrap; }}
  .pass {{ background: rgba(52, 211, 153, .075); border: 1px solid rgba(52, 211, 153, .24); color: #a7f3d0; }}
  .pass b {{ color: #6ee7b7; }}
  .fail {{ background: rgba(248, 113, 113, .065); border: 1px solid rgba(248, 113, 113, .22); color: #fecaca; }}
  .fail b {{ color: #fca5a5; }}
</style></head>
<body>
  <div class="flow">
    <div class="grid"></div>
    <div class="head">
      <div>
        <div class="eyebrow">HOW IT WORKS</div>
        <h2>From raw annotations to a verified dataset</h2>
        <p class="sub">Every conversion is staged, re-read, and checked before anything is published.</p>
      </div>
      <div class="legend"><span><i class="ld ld1"></i>Read-only source</span><span><i class="ld ld2"></i>Hidden staging folder</span><span><i class="ld ld3"></i>Atomic publish</span></div>
    </div>
    <div class="steps">{steps_html}
    </div>
    <div class="outcomes">
      <div class="outcome pass"><b>✓ Pass</b> output + conversion-report.json are published atomically.</div>
      <div class="outcome fail"><b>✕ Refuse</b> mismatch or strict loss → staging deleted, exit 1, nothing published.</div>
    </div>
  </div>
</body></html>
"""


def render(brave: Path, out_dir: Path) -> list[Path]:
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as exc:  # pragma: no cover - developer tool
        raise SystemExit("Install Playwright first: python -m pip install playwright") from exc

    out_dir.mkdir(parents=True, exist_ok=True)
    sessions = _capture_terminal_sessions()
    jobs = [
        ("banner.png", banner_html(), 1280, 640),
        ("terminal-demo.png", terminal_html(sessions), 1440, 780),
        ("workflow.png", workflow_html(), 1280, 600),
    ]
    written: list[Path] = []
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(
            executable_path=str(brave), headless=True, args=["--no-sandbox", "--disable-gpu"]
        )
        try:
            for filename, html_text, width, height in jobs:
                page = browser.new_page(
                    viewport={"width": width, "height": height}, device_scale_factor=1
                )
                page.set_content(html_text, wait_until="load")
                page.evaluate("document.fonts.ready")
                page.wait_for_timeout(120)
                target = out_dir / filename
                page.screenshot(path=str(target), full_page=False)
                page.close()
                written.append(target)
        finally:
            browser.close()
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--brave", help="path to the Brave browser executable")
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR), help="output folder for PNGs")
    args = parser.parse_args()
    brave = find_brave(args.brave)
    print(f"Rendering with Brave: {brave}")
    for path in render(brave, Path(args.out_dir)):
        print(f"Wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
