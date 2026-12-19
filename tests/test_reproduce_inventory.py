from scripts import reproduce_all


def test_inventory_excludes_local_credentials_but_keeps_env_example(tmp_path, monkeypatch):
    (tmp_path / ".env").write_text("private", encoding="utf-8")
    (tmp_path / ".env.local").write_text("private", encoding="utf-8")
    (tmp_path / ".env.example").write_text("SAFE=example\n", encoding="utf-8")
    (tmp_path / "credentials.json").write_text("private", encoding="utf-8")
    (tmp_path / "private.pem").write_text("private", encoding="utf-8")
    (tmp_path / ".aws").mkdir()
    (tmp_path / ".aws" / "credentials").write_text("private", encoding="utf-8")
    (tmp_path / ".venv").mkdir()
    (tmp_path / ".venv" / "local.py").write_text("private", encoding="utf-8")
    (tmp_path / "README.md").write_text("public", encoding="utf-8")
    monkeypatch.setattr(reproduce_all, "ROOT", tmp_path)

    files = reproduce_all.inventory()

    assert set(files) == {".env.example", "README.md"}
