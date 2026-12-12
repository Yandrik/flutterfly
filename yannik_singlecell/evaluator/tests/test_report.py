import base64
import json
import re
import subprocess
from dataclasses import asdict
from html import unescape
from html.parser import HTMLParser
from urllib.parse import unquote

import pytest
from conftest import draw_butterfly

from flutterfly_eval import cli
from flutterfly_eval.archive import ArchiveEntry, media_url
from flutterfly_eval.report import generate_showcase_report

EVIL = "<script>alert(\"x\")</script> & 'quotes'"
VOID = {"meta", "img", "br", "hr", "link", "input", "source"}


class Page(HTMLParser):
    """Collects tags and text, and fails on unbalanced markup."""

    def __init__(self, html):
        super().__init__()
        self.tags, self.stack, self.text = [], [], ""
        self.feed(html)
        self.close()
        assert not self.stack

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))
        if tag not in VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        assert self.stack.pop() == tag

    def handle_data(self, data):
        if self.stack and self.stack[-1] != "style":
            self.text += data

    def all(self, tag, key):
        return [a[key] for t, a in self.tags if t == tag and key in a]


def entry(i, score, organism=True, **changes):
    exp_id = f"exp-{i:05}"
    media = {
        "thumb_url": media_url(f"runs/{exp_id}/macro_final.png"),
        "best_crop_url": media_url(f"runs/{exp_id}/best_crop.png") if organism else None,
        "motion_strip_url": media_url(f"runs/{exp_id}/motion_strip.png") if organism else None,
    }
    config = {"init_mode": "clonal", "target_pop": 100_000, "lenia_strength": 0.25, "seed": i}
    return ArchiveEntry(
        exp_id, seed=i, tick=3200, pc1=i * 0.1, pc2=-i * 0.07,
        butterfly_score=score, symmetry_score=score / 10, oe_score=0.05, live_count=1234,
        best_roi={"cx": 10.0, "cy": 20.0, "radius": 30.0} if organism else None,
        config=config, **({"preset_name": "g0_clonal"} | media | changes),
    )  # fmt: skip


def write_archive(directory, entries):
    for e in entries:
        run = directory / "runs" / e.exp_id
        run.mkdir(parents=True)
        for url in (e.thumb_url, e.best_crop_url, e.motion_strip_url):
            if url:
                draw_butterfly(32).save(run / url.rsplit("/", 1)[1])
    data = {
        "format_version": 1,
        "updated_unix_ms": 1_800_000_000_000,
        "target_name": "synthetic",
        "embedder_model": "ViT-B-16-SigLIP/webli",
        "total_evaluated": 4321,
        "total_early_stopped": 77,
        "total_admitted": len(entries),
        "entries": [asdict(e) for e in entries],
    }
    (directory / "archive.json").write_text(json.dumps(data))


@pytest.fixture
def archive(tmp_path):
    directory = tmp_path / "my archive"
    write_archive(
        directory,
        [
            entry(1, 1.0),
            entry(2, 3.0),
            entry(3, 2.0, vlm_caption=EVIL, preset_name=EVIL),
            entry(4, -1.95, organism=False),
            entry(5, 9.0, status="retired"),
        ],
    )
    return directory


def test_relative_links(tmp_path, archive):
    output = tmp_path / "site" / "report.html"
    assert generate_showcase_report(archive, output) == output
    page = Page(output.read_text())
    sources = page.all("img", "src")
    assert len(sources) == 3 * 3 + 1
    assert all(s.startswith("../my%20archive/runs/") for s in sources)
    assert all((output.parent / unquote(s)).is_file() for s in sources)
    for expected in ("4,321", "77", "ViT-B-16-SigLIP/webli", "lenia_strength", "no image"):
        assert expected in page.text
    assert not any(t == "script" for t, _ in page.tags)


def test_ranking_and_scatter(tmp_path, archive):
    output = generate_showcase_report(archive, tmp_path / "r.html", top=2)
    page = Page(output.read_text())
    assert page.all("article", "id") == ["exp-00002", "exp-00003"]
    # All entries are plotted, two more circles are the legend, and links lead to existing cards.
    assert len(page.all("circle", "cx")) == 5 + 2
    assert page.all("a", "href") == ["#exp-00003", "#exp-00002"]
    labels = re.findall(r'class="hit"[^>]*>([^<]+)<', output.read_text())
    assert labels == ["#1 exp-00002", "#2 exp-00003", "#3 exp-00001", "#4 exp-00004"]
    assert "exp-00005 · butterfly 9.00 · symmetry 0.90 · OE 0.050 · retired" in page.text
    # The retired entry's score is not shown as the best.
    assert re.search(r"Best butterfly score\s*3\.00", page.text)


def test_embedded_images_make_it_self_contained(tmp_path, archive):
    output = generate_showcase_report(archive, tmp_path / "r.html", embed_images=True)
    sources = Page(output.read_text()).all("img", "src")
    assert len(sources) == 10
    prefix = "data:image/png;base64,"
    assert all(s.startswith(prefix) for s in sources)
    expected = (archive / "runs/exp-00002/macro_final.png").read_bytes()
    assert base64.b64decode(sources[0].removeprefix(prefix)) == expected


def test_everything_from_the_archive_is_escaped(tmp_path, archive):
    ranking = [
        {"exp_id": "exp-00002", "caption": EVIL, "forced_hits": 2, "duel_points": 2.5, "duels": 3},
        {"exp_id": "exp-00001", "caption": "", "forced_hits": 0, "duel_points": 0, "duels": 2},
    ]
    (archive / "vlm_judge.json").write_text(json.dumps({"ranking": ranking}))
    html = generate_showcase_report(archive, tmp_path / "r.html").read_text()
    assert "<script" not in html
    page = Page(html)
    assert page.text.count(EVIL) == 3  # Two captions and a preset name.
    assert "duels won 2.5–0.5" in page.text and "picked as butterfly 2/2" in page.text
    assert "duels lost 0–2" in page.text


def test_media_outside_the_archive_is_ignored(tmp_path):
    (tmp_path / "secret.png").write_bytes(b"secret")
    directory = tmp_path / "a"
    write_archive(directory, [entry(1, 1.0, organism=False)])
    data = json.loads((directory / "archive.json").read_text())
    data["entries"][0]["thumb_url"] = media_url("../secret.png")
    (directory / "archive.json").write_text(json.dumps(data))
    html = generate_showcase_report(directory, tmp_path / "r.html", embed_images=True).read_text()
    assert not Page(html).all("img", "src")


def test_hero_section(tmp_path, archive):
    hero = tmp_path / "hero"
    hero.mkdir()
    draw_butterfly(32).save(hero / "p.png")
    (hero / "v.mp4").write_bytes(b"mp4")
    meta = {
        "exp_id": "exp-00002", "directory": str(hero), "preview": "p.png", "video": "v.mp4",
        "copies": 4, "grid_size": 1024, "target_pop": 1_000_000, "warmup_ticks": 120,
    }  # fmt: skip
    (archive / "hero_meta.json").write_text(json.dumps(meta))
    page = Page(generate_showcase_report(archive, tmp_path / "r.html").read_text())
    assert page.all("video", "src") == ["hero/v.mp4"]
    assert "hero/p.png" in page.all("img", "src") and "1,000,000" in page.text
    embedded = generate_showcase_report(archive, tmp_path / "e.html", embed_images=True)
    page = Page(embedded.read_text())
    assert not page.all("video", "src") and "v.mp4" in page.text


def test_commands_run_in_a_shell(tmp_path, archive):
    """Runs the copied text against a `sim-server` that writes down its arguments."""
    html = generate_showcase_report(archive, tmp_path / "r.html").read_text()
    card = html.split('id="exp-00002"')[1].split("</article>")[0]
    blocks = [unescape(b) for b in re.findall(r"<pre>(.*?)</pre>", card, re.DOTALL)]
    assert len(blocks) == 2
    root, tools = tmp_path / "root", tmp_path / "bin"
    server = root / "target" / "release" / "sim-server"
    server.parent.mkdir(parents=True)
    tools.mkdir()
    for tool in (server, tools / "uv"):
        tool.write_text(f'#!/bin/sh\necho "$@" >> {tmp_path}/log\n')
        tool.chmod(0o755)
    subprocess.run(
        ["sh", "-e", "-c", "\n".join(blocks)], cwd=root, check=True,
        env={"PATH": f"{tools}:/usr/bin:/bin"},
    )  # fmt: skip
    config = json.loads((root / "replay/exp-00002/config.json").read_text())
    assert config["seed"] == 2 and config["lenia_strength"] == 0.25
    log = (tmp_path / "log").read_text().splitlines()
    run = "replay/exp-00002"
    assert log == [
        f"run --preset {run}/config.json --ticks 3200 --eval-interval 3200 "
        f"--keep-last-checkpoints 1 --out-dir {run}",
        f"export-specimen --checkpoint {run}/ckpt_t003200.flf --cx 10.000 --cy 20.000 "
        f"--radius 42.000 --output {run}/specimen.flsp",
        f"breed-hero --specimen {run}/specimen.flsp --config {run}/ckpt_t003200.flf "
        f"--output {run}/hero.flf --preview-png {run}/hero_preview_6x.png",
        f"run --project evaluator flutterfly-eval breed-hero --archive-dir {archive} "
        "--exp-id exp-00002",
    ]


def test_empty_archive_and_cli(tmp_path):
    write_archive(tmp_path, [])
    output = tmp_path / "r.html"
    assert cli.main(["report", "--archive-dir", str(tmp_path), "--output", str(output)]) == 0
    assert "The archive is empty" in Page(output.read_text()).text
    (tmp_path / "archive.json").unlink()
    assert cli.main(["report", "--archive-dir", str(tmp_path), "--output", str(output)]) == 1
