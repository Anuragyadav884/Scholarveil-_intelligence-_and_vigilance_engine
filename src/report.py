"""
HTML session-report renderer. Turns the SQLite anomaly history into a
self-contained HTML page a proctor can review or archive as evidence:
summary stats, per-type counts (raw vs confirmed), and a chronological
timeline. No template engine needed -- the page is small and static.
"""
import html
from datetime import datetime, timezone

_ANOMALY_LABELS = {
    "no_face_detected": ("No face detected", "#f85149"),
    "multiple_faces_detected": ("Multiple faces", "#f85149"),
    "identity_mismatch": ("Identity mismatch", "#f85149"),
    "head_pose_deviation": ("Head pose deviation", "#e3b341"),
    "gaze_off_screen": ("Gaze off screen", "#e3b341"),
    "landmarks_not_detected": ("Landmarks not detected", "#7f8aa3"),
}


def _fmt_ts(ts: float) -> str:
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def render_report(session_id: str, summary: dict, timeline: list[dict]) -> str:
    sid = html.escape(session_id)
    frames = summary.get("frames_analyzed", 0)
    counts = summary.get("anomaly_counts", {})
    confirmed_counts = summary.get("confirmed_anomaly_counts", {})

    count_rows = ""
    for atype in sorted(counts, key=counts.get, reverse=True):
        label, color = _ANOMALY_LABELS.get(atype, (atype, "#7f8aa3"))
        count_rows += (
            f"<tr><td><span class='dot' style='background:{color}'></span>{html.escape(label)}</td>"
            f"<td>{counts[atype]}</td><td>{confirmed_counts.get(atype, 0)}</td></tr>"
        )
    if not count_rows:
        count_rows = "<tr><td colspan='3' class='muted'>No anomalies recorded.</td></tr>"

    timeline_rows = ""
    for event in timeline:
        label, color = _ANOMALY_LABELS.get(event["type"], (event["type"], "#7f8aa3"))
        badge = "<span class='badge confirmed'>confirmed</span>" if event["confirmed"] else "<span class='badge'>raw</span>"
        timeline_rows += (
            f"<tr><td class='muted'>{_fmt_ts(event['ts'])}</td>"
            f"<td><span class='dot' style='background:{color}'></span>{html.escape(label)}</td>"
            f"<td>{badge}</td></tr>"
        )
    if not timeline_rows:
        timeline_rows = "<tr><td colspan='3' class='muted'>No events.</td></tr>"

    generated = datetime.now(tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    total_confirmed = sum(confirmed_counts.values())

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>Session Report — {sid}</title>
<style>
  body {{ font-family: -apple-system, "Segoe UI", sans-serif; background: #0a0e14; color: #d5dae3;
         margin: 0; padding: 32px; line-height: 1.5; }}
  h1 {{ font-size: 20px; color: #fff; margin: 0 0 4px; }}
  .muted {{ color: #7f8aa3; font-size: 13px; }}
  .cards {{ display: flex; gap: 14px; margin: 22px 0; flex-wrap: wrap; }}
  .card {{ background: #12161f; border: 1px solid #262c3a; border-radius: 10px; padding: 14px 20px; min-width: 140px; }}
  .card .num {{ font-size: 26px; font-weight: 700; color: #fff; }}
  .card .lbl {{ font-size: 11px; color: #7f8aa3; text-transform: uppercase; letter-spacing: .05em; }}
  table {{ border-collapse: collapse; width: 100%; max-width: 760px; background: #12161f;
           border: 1px solid #262c3a; border-radius: 10px; overflow: hidden; margin-bottom: 26px; }}
  th, td {{ text-align: left; padding: 9px 14px; font-size: 13px; border-bottom: 1px solid #262c3a; }}
  th {{ color: #7f8aa3; font-size: 11px; text-transform: uppercase; letter-spacing: .05em; }}
  tr:last-child td {{ border-bottom: none; }}
  .dot {{ display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 8px; }}
  .badge {{ font-size: 10px; padding: 2px 8px; border-radius: 10px; background: #262c3a; color: #7f8aa3; }}
  .badge.confirmed {{ background: rgba(248,81,73,.15); color: #f85149; border: 1px solid rgba(248,81,73,.4); }}
</style>
</head>
<body>
<h1>Exam Session Report — {sid}</h1>
<div class="muted">Generated {generated}</div>

<div class="cards">
  <div class="card"><div class="num">{frames}</div><div class="lbl">Frames analyzed</div></div>
  <div class="card"><div class="num">{sum(counts.values())}</div><div class="lbl">Raw anomaly events</div></div>
  <div class="card"><div class="num">{total_confirmed}</div><div class="lbl">Confirmed events</div></div>
  <div class="card"><div class="num">{"yes" if summary.get("has_reference") else "no"}</div><div class="lbl">Reference registered</div></div>
</div>

<h2 style="font-size:14px;color:#fff;">Anomaly counts</h2>
<table>
  <tr><th>Type</th><th>Raw</th><th>Confirmed</th></tr>
  {count_rows}
</table>

<h2 style="font-size:14px;color:#fff;">Timeline</h2>
<table>
  <tr><th>Time</th><th>Anomaly</th><th>Status</th></tr>
  {timeline_rows}
</table>
</body>
</html>"""
