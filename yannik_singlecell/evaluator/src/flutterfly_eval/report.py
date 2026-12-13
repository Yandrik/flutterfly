"""Static HTML showcase of an archive: KPIs, PCA atlas, ranked organisms and replay commands."""

from __future__ import annotations

import base64
import json
import math
import mimetypes
import os
import shlex
from collections.abc import Sequence
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from urllib.parse import quote

from .archive import _replace, butterfly_rank_key, entry_rank_key, media_url
from .hero import (
    HERO_META,
    genome_bank_candidates,
    load_vlm_ranking,
    replay_config,
    specimen_region,
)
from .sim import _REPO

LABELED_HITS = 5
PHYSICS_KEYS = (
    "init_mode", "sensor_frame", "target_pop", "num_oases", "oasis_power", "ambient_energy",
    "lenia_strength", "lenia_sigma", "motor_strength", "chirality_scale", "drag", "cost_basal",
    "emit_strength", "affinity_gain", "mutations_per_genome",
)  # fmt: skip
#: One hue for the butterfly score, from receding to bright on the dark surface.
RAMP = ("#1757ac", "#2370cd", "#338ced", "#6aabf1", "#9dc8f7", "#cce3fd")

CSS = """
:root { color-scheme: dark; --bg: #07090d; --card: #10141b; --line: #232a36; --ink: #eef1f6;
  --dim: #9aa4b5; --good: #5fd38d; --bad: #f08a7c; --accent: #6aabf1; }
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif; }
main { max-width: 1120px; margin: 0 auto; padding: 40px 16px 64px; }
h1 { font-size: 30px; line-height: 1.2; margin: 0 0 6px; }
h2 { font-size: 20px; margin: 48px 0 14px; }
h3 { font-size: 17px; margin: 0; }
p { margin: 0 0 12px; }
a { color: var(--accent); }
.dim, figcaption, dt { color: var(--dim); }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px;
  margin: 28px 0 0; }
.kpis div, .card, .panel { background: var(--card); border: 1px solid var(--line);
  border-radius: 10px; }
.kpis div { padding: 12px 14px; }
.kpis dt { font-size: 13px; }
.kpis dd { margin: 2px 0 0; font-size: 22px; font-weight: 600; overflow-wrap: anywhere; }
.kpis dd.text { font-size: 15px; line-height: 1.7; }
.panel { padding: 14px; overflow-x: auto; }
svg { display: block; width: 100%; min-width: 560px; height: auto; }
svg text { font: 12px system-ui, sans-serif; fill: var(--dim); }
svg text.hit { fill: var(--ink); font-weight: 600; paint-order: stroke; stroke: var(--card);
  stroke-width: 4px; }
svg a:hover circle, svg a:focus circle { stroke: var(--ink); stroke-width: 3; }
.card { padding: 18px; margin: 0 0 18px; scroll-margin-top: 12px; }
.card:target { border-color: var(--accent); }
.card header { display: flex; flex-wrap: wrap; gap: 6px 12px; align-items: center;
  margin-bottom: 14px; }
.rank { font-size: 20px; font-weight: 700; color: var(--accent); }
.badge { border: 1px solid var(--line); border-radius: 99px; padding: 1px 10px; font-size: 13px; }
.badge.good { color: var(--good); border-color: currentColor; }
.badge.bad { color: var(--bad); border-color: currentColor; }
.body { display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr) minmax(0, 1.2fr);
  gap: 16px; }
figure { margin: 0; min-width: 0; }
figure img, figure video, .missing { display: block; width: 100%; border-radius: 6px;
  background: #030509; }
.missing { aspect-ratio: 1; display: grid; place-items: center; color: var(--dim);
  border: 1px dashed var(--line); font-size: 13px; }
figcaption { font-size: 13px; margin-top: 5px; }
.strip { margin-top: 16px; }
table { width: 100%; border-collapse: collapse; font-variant-numeric: tabular-nums; }
td, th { padding: 3px 0; border-bottom: 1px solid var(--line); text-align: right; }
th { text-align: left; font-weight: 400; color: var(--dim); }
tr.total td, tr.total th { color: var(--ink); font-weight: 600; }
blockquote { margin: 0 0 14px; padding-left: 12px; border-left: 3px solid var(--accent);
  overflow-wrap: anywhere; }
.physics { display: grid; grid-template-columns: repeat(auto-fill, minmax(165px, 1fr));
  gap: 6px 16px; margin: 16px 0 0; font-size: 13px; }
.physics dd { margin: 0; overflow-wrap: anywhere; }
details { margin-top: 12px; }
summary { cursor: pointer; color: var(--accent); }
pre { margin: 8px 0 0; padding: 12px; background: #05070a; border: 1px solid var(--line);
  border-radius: 6px; overflow-x: auto; font: 12.5px/1.55 ui-monospace, monospace;
  user-select: all; }
.hero { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 16px; }
@media (max-width: 760px) { .kpis { grid-template-columns: 1fr 1fr; }
  .body { grid-template-columns: 1fr 1fr; }
  .scores { grid-column: 1 / -1; } }
"""


def _text(value: object) -> str:
    return escape(str(value), quote=True)


def _num(value: float | None, digits: int = 2) -> str:
    return "–" if value is None else f"{value:,.{digits}f}"


class _Media:
    """Turns files into `src` values: links relative to the report, or data URIs."""

    def __init__(self, archive_dir: Path, output_html: Path, embed: bool):
        self.archive_dir = archive_dir.resolve()
        self.base = output_html.resolve().parent
        self.embed = embed

    def link(self, path: Path) -> str:
        return quote(Path(os.path.relpath(path, self.base)).as_posix())

    def file(self, path: Path) -> str | None:
        if not path.is_file():
            return None
        if not self.embed:
            return self.link(path)
        mime = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"

    def archived(self, url: str | None) -> str | None:
        if not url:
            return None
        path = (self.archive_dir / url.removeprefix(media_url(""))).resolve()
        return self.file(path) if path.is_relative_to(self.archive_dir) else None


def _figure(src: str | None, caption: str, alt: str, cls: str = "") -> str:
    image = (
        f'<img src="{_text(src)}" alt="{_text(alt)}" loading="lazy">'
        if src
        else '<div class="missing">no image</div>'
    )
    return f'<figure class="{cls}">{image}<figcaption>{_text(caption)}</figcaption></figure>'


# ------------------------------------------------------------------------------------------------
# Scatter plot
# ------------------------------------------------------------------------------------------------


def _ramp_color(u: float) -> str:
    position = min(max(u, 0.0), 1.0) * (len(RAMP) - 1)
    i = min(int(position), len(RAMP) - 2)
    a, b = (bytes.fromhex(c[1:]) for c in RAMP[i : i + 2])
    return "#" + "".join(
        f"{round(x + (y - x) * (position - i)):02x}" for x, y in zip(a, b, strict=True)
    )


def _ticks(low: float, high: float) -> list[float]:
    step = 10 ** math.floor(math.log10((high - low) / 4))
    step *= next(m for m in (1, 2, 5, 10) if (high - low) / (step * m) <= 6)
    first = math.ceil(low / step)
    return [i * step for i in range(first, math.floor(high / step) + 1)]


def _scatter(entries: Sequence[dict], ranked: Sequence[dict], shown: int) -> str:
    """`ranked` is the leaderboard: its first rows are labeled, its first `shown` have a card."""
    if not entries:
        return '<p class="dim">The archive is empty.</p>'
    left, top, width, height = 56, 16, 840, 420

    def axis(key: str) -> tuple[float, float]:
        values = [e[key] for e in entries]
        low, high = min(values), max(values)
        pad = 0.08 * (high - low) or 0.1
        return low - pad, high + pad

    (x0, x1), (y0, y1) = axis("pc1"), axis("pc2")

    def px(v: float) -> float:
        return left + (v - x0) / (x1 - x0) * width

    def py(v: float) -> float:
        return top + (y1 - v) / (y1 - y0) * height

    out = [
        f"""<svg viewBox="0 0 {left + width + 16} {top + height + 92}" role="img"
aria-label="Archive entries by PC1 and PC2, colored by butterfly score">"""
    ]
    for v in _ticks(x0, x1):
        out.append(
            f'<line x1="{px(v):.1f}" x2="{px(v):.1f}" y1="{top}" y2="{top + height}" '
            f'stroke="#1b212c"/><text x="{px(v):.1f}" y="{top + height + 18}" '
            f'text-anchor="middle">{v:g}</text>'
        )
    for v in _ticks(y0, y1):
        out.append(
            f'<line x1="{left}" x2="{left + width}" y1="{py(v):.1f}" y2="{py(v):.1f}" '
            f'stroke="#1b212c"/><text x="{left - 8}" y="{py(v) + 4:.1f}" '
            f'text-anchor="end">{v:g}</text>'
        )
    out.append(
        f'<text x="{left + width / 2}" y="{top + height + 38}" text-anchor="middle">PC1</text>'
        f'<text transform="translate(12 {top + height / 2}) rotate(-90)" '
        'text-anchor="middle">PC2</text>'
    )

    # Entries without an organism have a constant placeholder score, which would flatten the scale.
    scores = [e["butterfly_score"] for e in entries if e.get("best_roi")]
    low, high = (min(scores), max(scores)) if scores else (0.0, 0.0)
    ranks = {e["exp_id"]: i for i, e in enumerate(ranked, 1)}
    # The best are drawn last, on top.
    for e in sorted(entries, key=lambda e: e["butterfly_score"]):
        exp_id, rank = e["exp_id"], ranks.get(e["exp_id"])
        has_organism = bool(e.get("best_roi"))
        if has_organism:
            u = (e["butterfly_score"] - low) / (high - low) if high > low else 1.0
            paint = f'fill="{_ramp_color(u)}" stroke="#10141b" stroke-width="2"'
        else:
            paint = 'fill="#10141b" stroke="#6b7485" stroke-width="1.5"'
        retired = e["status"] != "active"
        if retired:
            paint += ' opacity="0.45"'
        tip = (
            f"{exp_id} · butterfly {_num(e['butterfly_score'])} · symmetry "
            f"{_num(e['symmetry_score'])} · OE {_num(e['oe_score'], 3)}"
            + ("" if has_organism else " · no organism")
            + (" · retired" if retired else "")
        )
        dot = (
            f'<circle cx="{px(e["pc1"]):.1f}" cy="{py(e["pc2"]):.1f}" '
            f'r="{8 if rank and rank <= LABELED_HITS else 6}" {paint}>'
            f"<title>{_text(tip)}</title></circle>"
        )
        if rank and rank <= shown:
            dot = f'<a href="#{_text(quote(exp_id))}">{dot}</a>'
        out.append(dot)

    # Labels avoid the dots and each other: left, bottom, width, height.
    boxes = [(px(e["pc1"]) - 7, py(e["pc2"]) + 7, 14.0, 14.0) for e in entries]
    for rank, e in enumerate(ranked[:LABELED_HITS], 1):
        label = f"#{rank} {e['exp_id']}"
        x, y, w = px(e["pc1"]), py(e["pc2"]), 7.5 * len(label)
        # The first free spot among right, left, above, below and their neighbors.
        spots = [
            (bx, y + dy)
            for dy in (4, -14, 22, -30, 38, -46, 54)
            for bx in (x + 13, x - 13 - w, x - w / 2)
            if (bx != x - w / 2 or dy != 4)
            and bx >= left
            and bx + w <= left + width
            and top + 12 <= y + dy <= top + height - 4
        ]
        free = (
            (bx, by)
            for bx, by in spots
            if not any(
                bx < ox + ow and ox < bx + w and by - 12 < oy and oy - oh < by
                for ox, oy, ow, oh in boxes
            )
        )
        bx, by = next(free, spots[0] if spots else (x + 13, y + 4))
        boxes.append((bx, by, w, 12))
        out.append(f'<text class="hit" x="{bx:.1f}" y="{by:.1f}">{_text(label)}</text>')

    y = top + height + 62
    stops = "".join(
        f'<stop offset="{i / (len(RAMP) - 1):g}" stop-color="{c}"/>' for i, c in enumerate(RAMP)
    )
    if scores:
        out.append(
            f'<defs><linearGradient id="ramp">{stops}</linearGradient></defs>'
            f'<text x="{left}" y="{y + 10}">Butterfly score</text>'
            f'<text x="{left + 138}" y="{y + 10}" text-anchor="end">{_num(low)}</text>'
            f'<rect x="{left + 146}" y="{y}" width="150" height="12" rx="3" fill="url(#ramp)"/>'
            f'<text x="{left + 304}" y="{y + 10}">{_num(high)}</text>'
        )
    out.append(
        f'<circle cx="{left + 390}" cy="{y + 6}" r="6" fill="#10141b" stroke="#6b7485" '
        f'stroke-width="1.5"/><text x="{left + 402}" y="{y + 10}">no tracked organism</text>'
        f'<circle cx="{left + 552}" cy="{y + 6}" r="6" fill="{RAMP[3]}" opacity="0.45"/>'
        f'<text x="{left + 564}" y="{y + 10}">faded: retired</text></svg>'
    )
    return "".join(out)


# ------------------------------------------------------------------------------------------------
# Commands
# ------------------------------------------------------------------------------------------------


def _shell_path(path: Path) -> str:
    """Relative to the repository if possible: the commands are run from there."""
    path = path.resolve()
    if path.is_relative_to(_REPO):
        path = path.relative_to(_REPO)
    return shlex.quote(str(path))


def _command(program: str, *args: tuple[str, object]) -> str:
    return " \\\n  ".join([program, *(f"{flag} {value}" for flag, value in args)])


def replay_commands(archive_dir: Path, entry: dict) -> str:
    """Shell commands that replay the run to its last tick."""
    exp_id, tick = entry["exp_id"], entry["tick"]
    run = f"replay/{exp_id}"
    config = shlex.quote(f"{run}/config.json")
    banks = genome_bank_candidates(archive_dir, entry)
    args = [
        ("--preset", config),
        ("--ticks", tick),
        ("--eval-interval", tick),
        ("--keep-last-checkpoints", 1),
        ("--out-dir", shlex.quote(run)),
    ]
    note = ""
    if banks[0]:
        args.append(("--genome-bank", _shell_path(banks[0])))
        if None in banks:
            note = (
                "# Most children start from their parent's genomes. If the replay does not end "
                f"with\n# {entry['live_count']} live cells, run it without --genome-bank.\n"
            )
    return (
        f"mkdir -p {shlex.quote(run)}\n"
        f"cat > {config} <<'JSON'\n{json.dumps(replay_config(entry))}\nJSON\n"
        f"{note}{_command('target/release/sim-server run', *args)}"
    )


def breed_commands(archive_dir: Path, entry: dict) -> str:
    """Shell commands that breed the organism from the replayed checkpoint, and the short form."""
    cx, cy, radius = specimen_region(entry)
    run = f"replay/{entry['exp_id']}"
    checkpoint = shlex.quote(f"{run}/ckpt_t{entry['tick']:06}.flf")
    specimen, hero = shlex.quote(f"{run}/specimen.flsp"), shlex.quote(f"{run}/hero.flf")
    steps = [
        _command(
            "target/release/sim-server export-specimen",
            ("--checkpoint", checkpoint),
            ("--cx", f"{cx:.3f}"),
            ("--cy", f"{cy:.3f}"),
            ("--radius", f"{radius:.3f}"),
            ("--output", specimen),
        ),
        _command(
            "target/release/sim-server breed-hero",
            ("--specimen", specimen),
            ("--config", checkpoint),
            ("--output", hero),
            ("--preview-png", shlex.quote(f"{run}/hero_preview_6x.png")),
        ),
        "# Or everything at once, with the showcase video:\n"
        + _command(
            "uv run --project evaluator flutterfly-eval breed-hero",
            ("--archive-dir", _shell_path(archive_dir)),
            ("--exp-id", shlex.quote(entry["exp_id"])),
        ),
    ]
    return "\n\n".join(steps)


# ------------------------------------------------------------------------------------------------
# Page
# ------------------------------------------------------------------------------------------------


def _kpis(data: dict, active: list[dict]) -> str:
    def best(key: str, digits: int, rows: list[dict]) -> str:
        return _num(max((e[key] for e in rows), default=None), digits)

    organisms = [e for e in active if e.get("best_roi")]
    tiles = [
        ("Evaluated", f"{data['total_evaluated']:,}", ""),
        ("Admitted", f"{data['total_admitted']:,}", ""),
        ("Active", f"{len(active):,}", ""),
        ("Early stopped", f"{data['total_early_stopped']:,}", ""),
        ("Best butterfly score", best("butterfly_score", 2, organisms), ""),
        ("Best symmetry", best("symmetry_score", 2, organisms), ""),
        ("Best open-endedness", best("oe_score", 3, active), ""),
        ("Embedder", data["embedder_model"], "text"),
    ]
    return (
        '<dl class="kpis">'
        + "".join(
            f'<div><dt>{_text(name)}</dt><dd class="{cls}">{_text(value)}</dd></div>'
            for name, value, cls in tiles
        )
        + "</dl>"
    )


def _vlm(entry: dict, verdict: tuple[int, dict] | None) -> tuple[str, str]:
    """Badges and caption. Without a verdict, the caption in `archive.json` holds the summary."""
    if verdict is None:
        return "", entry.get("vlm_caption") or ""
    rank, v = verdict
    badges = [f'<span class="badge">VLM rank {rank}</span>']
    hits = v["forced_hits"]
    cls = "good" if hits == 2 else "bad" if hits == 0 else ""
    badges.append(f'<span class="badge {cls}">picked as butterfly {hits}/2</span>')
    if v["duels"]:
        won, lost = v["duel_points"], v["duels"] - v["duel_points"]
        cls, word = (
            ("good", "won") if won > lost else ("bad", "lost") if won < lost else ("", "drawn")
        )
        badges.append(f'<span class="badge {cls}">duels {word} {won:g}–{lost:g}</span>')
    return "".join(badges), v["caption"]


def _card(
    rank: int, entry: dict, verdict: tuple[int, dict] | None, archive_dir: Path, media: _Media
) -> str:
    exp_id = entry["exp_id"]
    badges, caption = _vlm(entry, verdict)
    roi = entry.get("best_roi")
    lineage = f"generation {entry['generation']}"
    if entry.get("parent_exp_id"):
        lineage += f", child of {entry['parent_exp_id']}"

    organism = []
    if float(entry.get("lifeform_score", 0.0) or 0.0) > 0.0:
        organism.append(("Lifeform score", _num(entry.get("lifeform_score", 0.0)), "total"))
        bd = entry.get("lifeform_breakdown") or {}
        if bd:
            organism.extend(
                [
                    ("Multi-organ", _num(bd.get("multi_organ_score", 0.0)), ""),
                    ("Distinctness", _num(bd.get("distinctness_score", 0.0)), ""),
                    ("Replication / fission", f"{_num(bd.get('replication_score', 0.0))} ({bd.get('fission_count', 0)} splits)", ""),
                    ("Agency & dynamics", _num(bd.get("agency_dynamics_score", 0.0)), ""),
                ]
            )
    organism.extend(
        [
            ("Butterfly score", _num(entry["butterfly_score"]), "total"),
            ("Organism quality", _num(entry.get("organism_score", 0.0)), ""),
            ("Calibrated target", _num(entry.get("target_cal", 0.0)), ""),
            ("Target margin", _num(entry["target_sim"], 3), ""),
            ("Symmetry", _num(entry["symmetry_score"], 3), ""),
        ]
    )
    if not roi:
        organism = [("Butterfly score", "no tracked organism", "total")]
    scores = organism + [
        ("Open-endedness", _num(entry["oe_score"], 3), "total"),
        ("Trend", _num(entry["oe_trend"], 3), ""),
        ("Lag", _num(entry["oe_lag"], 3), ""),
        ("Population novelty", _num(entry["oe_pop"], 3), ""),
        ("Self delta", _num(entry["oe_self"], 3), ""),
        ("Live cells", f"{entry['live_count']:,}", ""),
    ]
    rows = "".join(
        f'<tr class="{cls}"><th scope="row">{name}</th><td>{_text(value)}</td></tr>'
        for name, value, cls in scores
    )
    physics = "".join(
        f"<div><dt>{_text(key)}</dt><dd>{_text(entry['config'][key])}</dd></div>"
        for key in PHYSICS_KEYS
        if key in entry["config"]
    )
    strip = media.archived(entry.get("motion_strip_url"))
    commands = [("Replay", replay_commands(archive_dir, entry))]
    if roi:
        commands.append(("Breed", breed_commands(archive_dir, entry)))
    details = "".join(
        f"<details><summary>{name} commands</summary><pre>{_text(text)}</pre></details>"
        for name, text in commands
    )
    return f"""
<article class="card" id="{_text(exp_id)}">
<header><span class="rank">#{rank}</span><h3>{_text(exp_id)}</h3>
<span class="dim">{_text(entry["preset_name"])} · {_text(lineage)} · seed {_text(entry["seed"])}
· tick {_text(entry["tick"])}</span>{badges}</header>
{f"<blockquote>{_text(caption)}</blockquote>" if caption else ""}
<div class="body">
{_figure(media.archived(entry.get("thumb_url")), "Whole world", f"{exp_id}, whole world")}
{_figure(media.archived(entry.get("best_crop_url")), "Best organism", f"{exp_id}, best organism")}
<table class="scores">{rows}</table>
</div>
{_figure(strip, "Motion strip, oldest first", f"{exp_id}, motion strip", "strip") if strip else ""}
<dl class="physics">{physics}</dl>
{details}
</article>"""


def _hero(archive_dir: Path, media: _Media) -> str:
    path = archive_dir / HERO_META
    if not path.exists():
        return ""
    meta = json.loads(path.read_text())
    directory = Path(meta["directory"])
    figures = []
    video = directory / meta["video"] if meta["video"] else None
    if video and video.is_file():
        # Too large to embed, so a self-contained report only names it.
        figures.append(
            f'<p class="dim">The showcase video {_text(video.name)} is a separate file.</p>'
            if media.embed
            else f'<figure><video src="{_text(media.link(video))}" controls loop muted playsinline '
            'preload="metadata"></video><figcaption>Showcase video</figcaption></figure>'
        )
    preview = media.file(directory / meta["preview"])
    figures.append(_figure(preview, "Bred organism at 6x", f"{meta['exp_id']} in its hero world"))
    return f"""
<section><h2>Hero world</h2>
<p>{_text(meta["copies"])} copies of {_text(meta["exp_id"])} bred into a
{_text(meta["grid_size"])}² world for {_text(f"{meta['target_pop']:,}")} cells, settled for
{_text(meta["warmup_ticks"])} ticks.</p>
<div class="hero">{"".join(figures)}</div></section>"""


def _butterfly_lens_table(active: Sequence[dict], top: int = 10) -> str:
    """Secondary Butterfly Lens leaderboard table, rendered when Behavior-First scores exist."""
    if not any(float(e.get("lifeform_score", 0.0) or 0.0) > 0.0 for e in active):
        return ""
    bf_ranked = sorted(active, key=butterfly_rank_key, reverse=True)[:top]
    rows = "".join(
        f"<tr><th scope='row'>#{i} <a href='#{_text(quote(e['exp_id']))}'>{_text(e['exp_id'])}</a></th>"
        f"<td>{_num(e.get('butterfly_score', 0.0))}</td>"
        f"<td>{_num(e.get('lifeform_score', 0.0))}</td>"
        f"<td>{_num(e.get('symmetry_score', 0.0), 3)}</td>"
        f"<td>{_num(e.get('oe_score', 0.0), 3)}</td></tr>"
        for i, e in enumerate(bf_ranked, 1)
    )
    return (
        "<section><h2>Secondary Butterfly Lens leaderboard</h2>"
        "<div class='panel'><table><thead><tr><th>Entry</th><th>Butterfly</th>"
        "<th>Lifeform</th><th>Symmetry</th><th>OE</th></tr></thead>"
        f"<tbody>{rows}</tbody></table></div></section>"
    )


def generate_showcase_report(
    archive_dir: Path, output_html: Path, *, top: int = 20, embed_images: bool = False
) -> Path:
    """Writes the report and returns its path.

    Images are linked relative to the report, or put into it with `embed_images`. Only active
    entries are ranked; retired ones were replaced by a better neighbor and appear in the plot.
    """
    data = json.loads((archive_dir / "archive.json").read_text())
    entries = data["entries"]
    active = [e for e in entries if e["status"] == "active"]
    ranked = sorted(active, key=entry_rank_key, reverse=True)
    verdicts = {v["exp_id"]: (i, v) for i, v in enumerate(load_vlm_ranking(archive_dir), 1)}
    media = _Media(archive_dir, output_html, embed_images)
    updated = datetime.fromtimestamp(data["updated_unix_ms"] / 1000, UTC)
    cards = "".join(
        _card(rank, e, verdicts.get(e["exp_id"]), archive_dir, media)
        for rank, e in enumerate(ranked[:top], 1)
    )
    has_lifeform = any(float(e.get("lifeform_score", 0.0) or 0.0) > 0.0 for e in active)
    heading = (
        f"Top {min(top, len(ranked))} of {len(ranked)} active entries by lifeform score"
        if has_lifeform
        else f"Top {min(top, len(ranked))} of {len(ranked)} active entries by butterfly score"
    )
    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Flutterfly showcase</title>
<style>{CSS}</style>
</head>
<body><main>
<h1>Flutterfly showcase</h1>
<p class="dim">Archive of {updated:%Y-%m-%d %H:%M} UTC, searched for
{_text(data["target_name"])}</p>
{_kpis(data, active)}
{_hero(archive_dir, media)}
<section><h2>Archive atlas</h2>
<div class="panel">{_scatter(entries, ranked, top)}</div></section>
{_butterfly_lens_table(active, top=min(top, 10))}
<section><h2>{_text(heading)}</h2>
<p class="dim">Run the commands in each card from the directory that holds <code>evaluator/</code>
and <code>target/</code>.</p>
{cards or '<p class="dim">No active entries yet.</p>'}</section>
</main></body>
</html>
"""
    output_html.parent.mkdir(parents=True, exist_ok=True)
    _replace(output_html, page.encode())
    return output_html
