from radin_ai.review import review_python_source, review_project


def test_review_detects_dynamic_execution_and_shell_true():
    source = "import subprocess\neval(user_input)\nsubprocess.run(command, shell=True)\n"
    findings = review_python_source(source, "unsafe.py")
    rules = {item["rule"] for item in findings}
    assert "python.eval" in rules
    assert "python.subprocess.run" in rules
    assert "python.subprocess.shell_true" in rules


def test_review_detects_realistic_secret_pattern():
    source = 'token = "ghp_' + 'ABCDEFGHIJKLMNOPQRSTUVWXYZ123456' + '"\n'
    findings = review_python_source(source, "settings.py")
    assert any(item["rule"] == "secrets.possible_token" for item in findings)


def test_review_does_not_flag_its_own_pattern_definitions():
    findings = review_python_source('SECRET_PREFIX = "ghp_"\n', "safe.py")
    assert not any(item["rule"] == "secrets.possible_token" for item in findings)


def test_review_reports_syntax_errors():
    findings = review_python_source("def broken(:\n", "broken.py")
    assert findings[0]["rule"] == "python.syntax"
    assert findings[0]["severity"] == "error"


def test_project_review_scans_python_files_only(tmp_path):
    (tmp_path / "unsafe.py").write_text("eval(input())\n", encoding="utf-8")
    (tmp_path / "notes.md").write_text("eval(input())", encoding="utf-8")
    findings = review_project(tmp_path)
    assert len(findings) == 1
    assert findings[0]["path"] == "unsafe.py"


def test_review_detects_credential_in_comment():
    source = "# leaked token ghp_" + "ABCDEFGHIJKLMNOPQRSTUVWXYZ123456" + "\n"
    findings = review_python_source(source, "commented.py")
    assert any(item["rule"] == "secrets.possible_token" for item in findings)



def test_review_resolves_imported_aliases_for_dangerous_calls():
    source = (
        "import subprocess as sp\n"
        "from os import system as launch\n"
        "from pickle import loads as decode\n"
        "sp.run(command, shell=True)\n"
        "launch(user_command)\n"
        "decode(untrusted_data)\n"
    )
    findings = review_python_source(source, "aliases.py")
    rules = {item["rule"] for item in findings}
    assert "python.subprocess.run" in rules
    assert "python.subprocess.shell_true" in rules
    assert "python.os.system" in rules
    assert "python.pickle.loads" in rules
