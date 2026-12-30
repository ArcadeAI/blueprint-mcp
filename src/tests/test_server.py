"""Tool behavior with Gemini faked: no key and no network needed.

Run with: cd src && uv run --extra dev python -m pytest tests
"""

import sys
import time
from datetime import datetime
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import generator
import server

FILE_URI = "https://generativelanguage.googleapis.com/v1beta/files/abc123"


def caller(user_id):
    return SimpleNamespace(user_id=user_id, get_secret=lambda name: "not-a-real-key")


ALICE = caller("alice")
BOB = caller("bob")


def png_bytes():
    png = BytesIO()
    Image.new("RGB", (4, 4)).save(png, "PNG")
    return png.getvalue()


@pytest.fixture
def world(tmp_path, monkeypatch):
    output = tmp_path / "a" / "b" / "output"
    output.mkdir(parents=True)
    monkeypatch.chdir(output)
    monkeypatch.setattr(server, "_diagram_jobs", {})
    uploads = []

    def generate_content(**_):
        part = SimpleNamespace(inline_data=SimpleNamespace(data=png_bytes()))
        return SimpleNamespace(candidates=[SimpleNamespace(content=SimpleNamespace(parts=[part]))])

    def upload(file):
        uploads.append(Path(file).resolve(strict=True))
        return SimpleNamespace(uri=FILE_URI)

    def client(api_key):
        return SimpleNamespace(
            models=SimpleNamespace(generate_content=generate_content),
            files=SimpleNamespace(upload=upload),
        )

    monkeypatch.setattr(generator.genai, "Client", client)
    monkeypatch.setattr(server.genai, "Client", client)
    return SimpleNamespace(root=tmp_path, output=output, uploads=uploads)


def finish(context, started):
    assert started.startswith("Job ID: "), started
    job_id = started.splitlines()[0].removeprefix("Job ID: ")
    for _ in range(250):
        status = server.check_job_status(context, job_id)
        if status.startswith(("Complete", "Failed", "Job not found")):
            return job_id, status
        time.sleep(0.02)
    raise AssertionError(f"the job never finished: {status}")


@pytest.mark.parametrize(
    "diagram_type, prefix",
    [
        ("architecture", "diagram_architecture_"),
        ("ARCHITECTURE", "diagram_architecture_"),
        ("unknown", "diagram_generic_"),
        ("../../../architecture", "diagram_generic_"),
        ("..\\..\\architecture", "diagram_generic_"),
    ],
)
def test_image_is_named_after_the_validated_type(world, diagram_type, prefix):
    _, status = finish(ALICE, server.start_diagram_job(ALICE, "a box", diagram_type=diagram_type))
    assert status.startswith("Complete")
    assert [path.parent for path in world.uploads] == [world.output]
    assert world.uploads[0].name.startswith(prefix)
    assert list(world.root.rglob("*.png")) == []


def test_image_is_never_saved_outside_the_output_directory(world):
    # Make the intermediate directory exist, so the save itself would succeed.
    (world.output / "diagram_..").mkdir()
    images = generator.GeminiImageGenerator(api_key="k", output_dir=world.output)
    with pytest.raises(ValueError):
        images._save_image(png_bytes(), "diagram_../../../escaped")
    assert list(world.root.rglob("*.png")) == []


def test_images_saved_in_the_same_second_get_different_files(world):
    images = generator.GeminiImageGenerator(api_key="k", output_dir=world.output)
    paths = {images._save_image(png_bytes(), "diagram")[0] for _ in range(5)}
    assert len(paths) == 5


def test_a_job_is_only_visible_to_the_caller_who_started_it(world):
    job_id, status = finish(ALICE, server.start_diagram_job(ALICE, "a box"))
    assert status.startswith("Complete")

    assert server.check_job_status(BOB, job_id) == "Job not found"
    assert server.download_diagram(BOB, job_id) == "Job not found"

    assert server.download_diagram(ALICE, job_id).startswith("IMAGE|")


def test_an_edit_job_is_only_visible_to_the_caller_who_started_it(world):
    job_id, status = finish(ALICE, server.edit_diagram(ALICE, FILE_URI, "bigger"))
    assert status.startswith("Complete")
    assert server.download_diagram(BOB, job_id) == "Job not found"
    assert server.download_diagram(ALICE, job_id).startswith("IMAGE|")


def test_one_callers_jobs_do_not_evict_anothers(world):
    now = datetime.now()

    def add(owner, count):
        for i in range(count):
            server._diagram_jobs[f"{owner}-{i}"] = {
                "status": server.JobStatus.COMPLETE, "created": now, "completed": now, "owner": owner,
            }

    add("alice", 1)
    add("bob", server.MAX_JOBS_IN_MEMORY + 2)
    server._cleanup_old_jobs()

    owners = [job["owner"] for job in server._diagram_jobs.values()]
    assert owners.count("alice") == 1
    assert owners.count("bob") == server.MAX_JOBS_IN_MEMORY


@pytest.mark.parametrize(
    "file_uri",
    [
        "",
        "https://example.com/image.png",
        "gs://bucket/image.png",
        "file:///etc/hosts",
        "http://generativelanguage.googleapis.com/v1beta/files/abc123",
        "https://generativelanguage.googleapis.com.example.com/v1beta/files/abc123",
        "https://generativelanguage.googleapis.com/v1beta/files/../models",
        FILE_URI + "\n",
        FILE_URI + "?x=1",
    ],
)
def test_edit_rejects_uris_that_did_not_come_from_the_files_api(world, file_uri):
    assert server.edit_diagram(ALICE, file_uri, "bigger").startswith("Error: file_uri")
    assert server._diagram_jobs == {}
