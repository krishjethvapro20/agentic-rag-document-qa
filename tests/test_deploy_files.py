from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _read(*parts):
    return ROOT.joinpath(*parts).read_text(encoding="utf-8")


def test_dockerfile_runs_the_start_script_as_a_normal_user_on_the_space_port():
    text = _read("Dockerfile")
    assert "EXPOSE 7860" in text
    assert 'CMD ["python", "deploy/start.py"]' in text
    assert "USER user" in text


def test_start_script_binds_all_interfaces_and_defaults_to_demo_mode():
    text = _read("deploy", "start.py")
    assert 'server_name="0.0.0.0"' in text
    assert 'os.environ.setdefault("DEMO_MODE", "true")' in text


def test_space_header_declares_a_docker_space():
    text = _read("deploy", "hf_header.md")
    assert text.startswith("---\n")
    assert "sdk: docker" in text and "app_port: 7860" in text


def test_dockerignore_keeps_secrets_and_data_out():
    lines = {line.strip() for line in _read(".dockerignore").splitlines()}
    for needed in (".env", "data/", ".git"):
        assert needed in lines


def test_push_script_sends_only_tracked_files():
    text = _read("deploy", "push_to_hf.sh")
    assert "git archive HEAD" in text
    assert "git add -A" in text and "mktemp -d" in text
