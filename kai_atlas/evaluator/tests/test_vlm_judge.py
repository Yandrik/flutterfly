import json

import httpx
import pytest

from flutterfly_eval import vlm_judge as V
from flutterfly_eval.archive import Archive, ArchiveEntry, media_url


class FakeVlm:
    """Prefers pictures whose bytes say `butterfly`; `bias` always answers "the first image"."""

    def __init__(self, bias=False):
        self.bias = bias
        self.prompts = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        import base64

        assert request.url.path == "/v1/chat/completions"
        assert request.headers["authorization"] == "Bearer key"
        *images, text = json.loads(request.content)["messages"][0]["content"]
        raw = [base64.b64decode(i["image_url"]["url"].split(",")[1]) for i in images]
        prompt = text["text"]
        self.prompts.append(prompt)
        good = [b"butterfly" in r for r in raw]
        if prompt == V.CAPTION_PROMPT:
            answer = "A winged shape." if good[0] else "A blob."
        elif len(raw) == 1:
            wanted = V.TARGET_CHOICE if good[0] else V.DISTRACTOR_CHOICES[0]
            answer = next(line[0] for line in prompt.splitlines() if line.endswith(wanted))
        elif self.bias or good[0]:
            answer = "1"
        else:
            answer = "2" if good[1] else "0"
        return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})


def client(fake):
    return V.VlmClient("http://x/v1", "m", "key", transport=httpx.MockTransport(fake))


def test_ranks_and_counts_only_order_proof_wins():
    fake = FakeVlm()
    images = {"a": b"blob", "b": b"butterfly", "c": b"other blob"}
    ranking = V.judge_images(client(fake), images)
    assert ranking[0].exp_id == "b"
    assert (ranking[0].forced_hits, ranking[0].duel_points, ranking[0].duels) == (2, 2.0, 2)
    assert "butterfly" not in fake.prompts[0].lower()  # the caption is blind

    # A judge that always says "first" yields draws, whatever the pictures are.
    biased = V.judge_images(client(FakeVlm(bias=True)), images)
    assert all(v.duel_points == v.duels / 2 for v in biased)


def test_writes_captions_into_the_archive(tmp_path):
    archive = Archive(tmp_path, "mock")
    for i, content in enumerate([b"blob", b"butterfly", None]):
        e = ArchiveEntry(f"exp-{i:05}", target_sim=0.5)
        if content:
            run = tmp_path / "runs" / e.exp_id
            run.mkdir(parents=True)
            (run / "best_crop.png").write_bytes(content)
            e.best_crop_url = media_url(f"runs/{e.exp_id}/best_crop.png")
            e.best_roi = {}
        archive.submit(e, [1.0, float(i)])
    archive.save()
    V.run_vlm_judge(tmp_path, client(FakeVlm()))
    rows = json.loads((tmp_path / "archive.json").read_text())["entries"]
    assert rows[1]["vlm_caption"] == "A winged shape. [butterfly 2/2, duels 1/1]"
    assert rows[0]["vlm_caption"].startswith("A blob. [butterfly 0/2")
    assert rows[2]["vlm_caption"] is None
    report = json.loads((tmp_path / "vlm_judge.json").read_text())
    assert [r["exp_id"] for r in report["ranking"]] == ["exp-00001", "exp-00000"]


def test_http_errors_surface():
    broken = V.VlmClient(
        "http://x/v1", "m", transport=httpx.MockTransport(lambda r: httpx.Response(401))
    )
    with pytest.raises(httpx.HTTPStatusError):
        broken.ask("hi", [])
