"""The Rutgers Slurm helper and the A100 config: checked without a cluster (--dry-run prints the commands)."""

import importlib.util
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]


def load_helper():
    spec = importlib.util.spec_from_file_location("rutgers", ROOT / "scripts" / "rutgers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a100_config_matches_t4_shape():
    t4 = yaml.safe_load((ROOT / "configs/earnings_t4.yaml").read_text())
    a100 = yaml.safe_load((ROOT / "configs/earnings_a100.yaml").read_text())
    assert set(t4) <= set(a100)
    for k in ("task", "model_id", "data_dir", "lora_r", "lora_alpha", "lora_target_modules", "learning_rate"):
        assert a100[k] == t4[k], k
    # same effective batch, so the step counts are comparable
    assert (a100["per_device_train_batch_size"] * a100["gradient_accumulation_steps"]
            == t4["per_device_train_batch_size"] * t4["gradient_accumulation_steps"])
    assert a100["bf16"] and not a100["fp16"]
    assert a100["output_dir"] != t4["output_dir"]  # never overwrites the T4 adapter
    if a100.get("load_best_model_at_end"):
        assert a100["save_steps"] == a100["eval_steps"]


def test_submit_dry_run(capsys):
    helper = load_helper()
    helper.main(["--user", "abc123", "--dry-run", "submit", "train", "--gpu", "a6000:1"])
    out = capsys.readouterr().out
    assert "abc123@ilab1.cs.rutgers.edu" in out
    assert "sbatch --parsable -G a6000:1 slurm/train_a100.sbatch" in out
    assert "CONFIG=configs/earnings_a100.yaml RUN_EVAL=1" in out
    assert "BatchMode=yes" not in out or "ControlMaster=no" in out


def test_download_never_puts_token_on_command_line(capsys, monkeypatch):
    helper = load_helper()
    monkeypatch.setenv("HF_TOKEN", "hf_secret_value")
    helper.main(["--dry-run", "download"])
    out = capsys.readouterr().out
    assert "hf_secret_value" not in out
    assert "read -r HF_TOKEN" in out


def test_job_scripts_exist():
    helper = load_helper()
    for script in helper.JOBS.values():
        text = (ROOT / script).read_text()
        assert text.startswith("#!/bin/bash -l")
        assert "HF_HUB_OFFLINE=1" in text


def test_job_id_ignores_login_banner():
    helper = load_helper()
    banner = "-" * 76
    assert helper.parse_job_id(f"{banner}\n123456\n{banner}\n") == 123456
    assert helper.parse_job_id("98765;rlab\n") == 98765
    assert helper.parse_job_id(f"{banner}\n") is None
    assert helper.parse_job_id("") is None


def test_submit_stops_when_sbatch_fails(monkeypatch, capsys):
    helper = load_helper()
    banner = "-" * 76
    monkeypatch.setattr(helper.Cluster, "remote", lambda self, script, **kw: subprocess.CompletedProcess(
        [], 1, stdout=banner + "\n", stderr=""))
    with pytest.raises(SystemExit) as e:
        helper.main(["--user", "abc123", "submit", "train", "--gpu", "a100:1"])
    assert "did not submit" in str(e.value)
    assert "submitted" not in capsys.readouterr().out


def test_submit_prints_the_numeric_job_id(monkeypatch, capsys):
    helper = load_helper()
    monkeypatch.setattr(helper.Cluster, "remote", lambda self, script, **kw: subprocess.CompletedProcess(
        [], 0, stdout="-" * 76 + "\n4242\n", stderr=""))
    helper.main(["--user", "abc123", "submit", "train", "--gpu", "a100:1"])
    assert "submitted train as job 4242" in capsys.readouterr().out


def test_wait_rejects_a_placeholder_job_id():
    helper = load_helper()
    with pytest.raises(SystemExit):
        helper.main(["--user", "abc123", "--dry-run", "wait", "JOBNUMBER"])


def test_job_scripts_let_the_cluster_choose_cpus():
    for job in ("slurm/train_a100.sbatch", "slurm/serve_eval_a100.sbatch"):
        assert "cpus-per-task" not in (ROOT / job).read_text()


BANNER = """-----------------------------------------------------------------------------
Ubuntu 24.04.4 LTS 7.0.0-43-generic
-----------------------------------------------------------------------------
CPU Info:       AMD EPYC 7313 16-Core Processor - 64 cores
CUDA Driver:    12.9.2           GPUs: 8x NVIDIA RTX A4500
A T T E N T I O N:
- If you run CPU/Memory intensive or Long jobs, see the CS docs
-----------------------------------------------------------------------------
"""


def test_strip_banner_keeps_only_the_script_output():
    helper = load_helper()
    assert helper.strip_banner(BANNER + helper.OUTPUT_MARKER + "\nRUNNING\n") == "RUNNING\n"
    assert helper.strip_banner(BANNER + helper.OUTPUT_MARKER + "\n") == ""
    assert helper.strip_banner("RUNNING\n") == "RUNNING\n"  # no marker: left as it is


def test_job_state_reads_slurm_words_only():
    helper = load_helper()
    assert helper.job_state("RUNNING\n") == "RUNNING"
    assert helper.job_state("  CANCELLED by 123\n") == "CANCELLED"
    assert helper.job_state("") == ""
    assert helper.job_state(BANNER) == ""  # a banner that slipped through is not a state


def fake_ssh(helper, monkeypatch, outputs):
    """Every remote call returns the next stdout, with the login banner in front, as the cluster does."""
    calls = []

    def run(argv, input=None, text=True, check=True, stdout=None, stderr=None):
        calls.append(argv[-1])
        out = BANNER + (helper.OUTPUT_MARKER + "\n" if helper.OUTPUT_MARKER in argv[-1] else "") + outputs.pop(0)
        return subprocess.CompletedProcess(argv, 0, stdout=out if stdout else None, stderr="")

    monkeypatch.setattr(helper.subprocess, "run", run)
    monkeypatch.setattr(helper.time, "sleep", lambda s: None)
    return calls


def test_wait_sees_through_the_banner_and_ends(monkeypatch, capsys):
    helper = load_helper()
    # two polls while running, then gone from squeue; sacct says COMPLETED; then the log tail.
    fake_ssh(helper, monkeypatch, ["RUNNING\n", "RUNNING\n", "", "COMPLETED\n", "done: adapter in x\n"])
    helper.main(["--user", "abc123", "wait", "1543292"])
    out = capsys.readouterr().out
    assert out.count("job 1543292: RUNNING") == 1
    assert "job 1543292 ended: COMPLETED" in out
    assert "Ubuntu" not in out and "ATTENTION" not in out.replace(" ", "")


def test_submit_reads_job_id_after_banner(monkeypatch, capsys):
    helper = load_helper()
    fake_ssh(helper, monkeypatch, ["1543292\n"])
    helper.main(["--user", "abc123", "submit", "train", "--gpu", "a100:1"])
    assert "submitted train as job 1543292" in capsys.readouterr().out


def test_status_hides_the_banner(monkeypatch, capsys):
    helper = load_helper()
    fake_ssh(helper, monkeypatch, ["   1543292  finsight-train  RUNNING\n"])
    helper.main(["--user", "abc123", "status"])
    out = capsys.readouterr().out
    assert "finsight-train" in out and "Ubuntu" not in out


def test_tokenizer_dependencies_are_installed_everywhere():
    # A fresh venv without these can't load Mistral's tokenizer (the first A100 job stopped there).
    for req in ("requirements.txt", "requirements-serve.txt"):
        text = (ROOT / req).read_text()
        assert "sentencepiece" in text and "protobuf" in text, req
    assert "sentencepiece, google.protobuf" in (ROOT / "slurm" / "setup.sh").read_text()


def test_submit_compare_dry_run(capsys):
    helper = load_helper()
    helper.main(["--user", "abc123", "--dry-run", "submit", "compare", "--gpu", "a100:1"])
    out = capsys.readouterr().out
    assert "base rag" in out
    assert "sbatch --parsable -G a100:1 slurm/compare_a100.sbatch" in out


def test_submit_compare_rejects_unknown_system(capsys):
    helper = load_helper()
    with pytest.raises(SystemExit) as e:
        helper.main(["--dry-run", "submit", "compare", "--systems", "rag,finetuned"])
    assert "base, rag" in str(e.value)


def test_compare_job_writes_next_to_the_finetuned_run():
    text = (ROOT / "slurm/compare_a100.sbatch").read_text()
    assert "--out-dir results/compare_a100" in text
    assert "--cpus-per-task" not in text
    assert "--report" in text


def fake_connect(helper, monkeypatch, tmp_path, checks):
    """ssh -O check answers from `checks` in order; ssh -G names a socket under tmp_path; the login succeeds."""
    monkeypatch.setattr(helper, "CONTROL_PATH", str(tmp_path / "cm-finsight-%C"))
    monkeypatch.setattr(helper.sys.stdin, "isatty", lambda: True)
    sock = tmp_path / "cm-finsight-abc123"
    calls = []

    def run(argv, input=None, text=True, check=True, stdout=None, stderr=None, timeout=None):
        calls.append(argv)
        rc, out = 0, ""
        if "-O" in argv:
            rc = checks.pop(0)
        elif "-G" in argv:
            out = f"user abc123\ncontrolpath {sock}\n"
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="")

    monkeypatch.setattr(helper.subprocess, "run", run)
    return sock, calls


def test_connect_removes_a_stale_socket_and_checks_the_master(monkeypatch, tmp_path, capsys):
    helper = load_helper()
    sock, calls = fake_connect(helper, monkeypatch, tmp_path, checks=[255, 0])  # dead before, alive after
    sock.write_text("")  # left over from an earlier session
    helper.main(["--user", "abc123", "connect"])
    out = capsys.readouterr().out
    assert not sock.exists()
    assert "Removed a stale connection file" in out
    assert "Connected to abc123@ilab1.cs.rutgers.edu" in out
    assert any("ControlMaster=yes" in a for a in calls[-3])  # the login itself, before the final check and probe
    assert calls[-1][-1] == "true"  # the probe runs a no-op on the cluster through the new master


def test_connect_fails_loudly_when_no_master_starts(monkeypatch, tmp_path, capsys):
    helper = load_helper()
    fake_connect(helper, monkeypatch, tmp_path, checks=[255, 255])
    with pytest.raises(SystemExit) as e:
        helper.main(["--user", "abc123", "connect"])
    assert "shared connection did not start" in str(e.value)
    assert "Connected to" not in capsys.readouterr().out


def test_connect_reuses_a_live_master(monkeypatch, tmp_path, capsys):
    helper = load_helper()
    _, calls = fake_connect(helper, monkeypatch, tmp_path, checks=[0])
    helper.main(["--user", "abc123", "connect"])
    assert "Already connected" in capsys.readouterr().out
    assert not any("ControlMaster=yes" in a for argv in calls for a in argv)  # no second password prompt


def fake_flaky_ssh(helper, monkeypatch, replies, master_up=True):
    """Remote calls answer from `replies` as (exit code, stdout); ssh -O check reports the master as up or down."""
    def run(argv, input=None, text=True, check=True, stdout=None, stderr=None, timeout=None):
        if "-O" in argv:
            return subprocess.CompletedProcess(argv, 0 if master_up else 255, stdout="", stderr="")
        rc, out = replies.pop(0)
        out = BANNER + helper.OUTPUT_MARKER + "\n" + out if rc == 0 else ""
        return subprocess.CompletedProcess(argv, rc, stdout=out if stdout else None, stderr="")

    monkeypatch.setattr(helper.subprocess, "run", run)
    monkeypatch.setattr(helper.time, "sleep", lambda s: None)


def test_wait_stops_with_a_clear_message_when_the_connection_is_gone(monkeypatch, capsys):
    helper = load_helper()
    fake_flaky_ssh(helper, monkeypatch, [(0, "PENDING\n"), (255, "")], master_up=False)
    with pytest.raises(SystemExit) as e:
        helper.main(["--user", "abc123", "wait", "1545674"])
    msg = str(e.value)
    assert "Lost the connection" in msg and "keeps going" in msg and "status 1545674" in msg
    assert "PENDING" in msg
    assert "ended: UNKNOWN" not in capsys.readouterr().out


def test_wait_rides_out_a_brief_ssh_hiccup(monkeypatch, capsys):
    helper = load_helper()
    fake_flaky_ssh(helper, monkeypatch, [(0, "PENDING\n"), (255, ""), (0, "RUNNING\n"), (1, ""),
                                         (0, "COMPLETED\n"), (0, "done: x\n")], master_up=True)
    helper.main(["--user", "abc123", "wait", "1545674"])
    out = capsys.readouterr().out
    assert "job 1545674: RUNNING" in out
    assert "ended: COMPLETED" in out


def test_submit_live_sends_the_sec_name_on_stdin(capsys, monkeypatch):
    helper = load_helper()
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@example.com")
    seen = {}
    real_run = helper.Cluster._run

    def spy(self, argv, **kw):
        seen["stdin"] = kw.get("stdin")
        return real_run(self, argv, **kw)

    monkeypatch.setattr(helper.Cluster, "_run", spy)
    helper.main(["--dry-run", "submit", "live", "--dates", "2026-10-28,2026-10-29", "--time", "4:00:00"])
    out = capsys.readouterr().out
    assert "jane@example.com" not in out
    assert seen["stdin"] == "Jane Doe jane@example.com\n"
    assert "read -r SEC_USER_AGENT" in out
    assert "--time=4:00:00" in out and "slurm/live_a100.sbatch" in out
    # The GPU nodes have no internet: the login node fetches each day first, and only then is the job queued.
    fetch_28 = out.index("backfill --date 2026-10-28 --fetch-only")
    fetch_29 = out.index("backfill --date 2026-10-29 --fetch-only")
    assert fetch_28 < fetch_29 < out.index("sbatch --parsable")
    assert "--fetch-only ) && " in out   # a failed fetch stops before sbatch


def test_score_live_runs_on_the_login_node_with_the_sec_name(capsys, monkeypatch):
    helper = load_helper()
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@example.com")
    seen = {}
    real_run = helper.Cluster._run

    def spy(self, argv, **kw):
        seen["stdin"] = kw.get("stdin")
        return real_run(self, argv, **kw)

    monkeypatch.setattr(helper.Cluster, "_run", spy)
    helper.main(["--dry-run", "score-live"])
    out = capsys.readouterr().out
    assert seen["stdin"] == "Jane Doe jane@example.com\n" and "jane@example.com" not in out
    assert "sbatch" not in out and "results/live_a100 score" in out
    assert "finsight.dashboard --live results/live_a100" in out and "SUMMARY.md" in out


def test_score_live_needs_the_sec_name(monkeypatch):
    helper = load_helper()
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(helper.Cluster, "_run",
                        lambda self, argv, **kw: pytest.fail("should stop before connecting"))
    with pytest.raises(SystemExit) as e:
        helper.main(["score-live"])
    assert "SEC_USER_AGENT" in str(e.value)


@pytest.mark.parametrize("argv, msg", [
    (["submit", "live", "--dates", "Oct 28"], "--dates"),
    (["submit", "live", "--dates", "2026-10-28;rm -rf ~"], "--dates"),
    (["submit", "demo", "--begin", "tomorrow; rm -rf ~"], "--begin"),
    (["submit", "demo", "--time", "2h"], "--time"),
])
def test_submit_rejects_bad_options(argv, msg, monkeypatch):
    helper = load_helper()
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@example.com")
    with pytest.raises(SystemExit) as e:
        helper.main(["--dry-run", *argv])
    assert msg in str(e.value)


def test_submit_live_needs_the_sec_name(monkeypatch):
    helper = load_helper()
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.setattr(helper.Cluster, "_run",
                        lambda self, argv, **kw: pytest.fail("should stop before connecting"))
    with pytest.raises(SystemExit) as e:
        helper.main(["submit", "live"])
    assert "SEC_USER_AGENT" in str(e.value)


def test_submit_demo_works_without_the_sec_name(capsys, monkeypatch):
    helper = load_helper()
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    helper.main(["--dry-run", "submit", "demo"])
    out = capsys.readouterr().out
    assert "slurm/demo_a100.sbatch" in out and "SEC_USER_AGENT" not in out


def test_demo_job_has_no_public_link():
    text = (ROOT / "slurm/demo_a100.sbatch").read_text()
    assert "--share" not in text.split("python app.py")[-1].split("app.py")[-1]
    assert "--host 0.0.0.0" in text and "DEMO_VENV" in text


def test_live_job_answers_offline_and_writes_where_fetch_looks():
    helper = load_helper()
    text = (ROOT / "slurm/live_a100.sbatch").read_text()
    assert 'LIVE_DIR="${LIVE_DIR:-results/live_a100}"' in text and "--offline answer" in text
    assert "SEC_USER_AGENT" not in text and "backfill" not in text   # nothing on the GPU node needs the internet
    assert "results/live_a100/" in (ROOT / "scripts/rutgers.py").read_text()
    assert helper.JOBS["live"] == "slurm/live_a100.sbatch"


def test_tunnel_forwards_to_the_jobs_node(monkeypatch, capsys):
    helper = load_helper()
    calls = []

    def fake_run(self, argv, **kw):
        calls.append(argv)
        if "squeue" in " ".join(argv):
            return subprocess.CompletedProcess(argv, 0, stdout="__finsight_output__\nRUNNING rlab2\n", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(helper.Cluster, "_run", fake_run)
    helper.main(["--user", "abc123", "tunnel", "1550001"])
    fwd = calls[-1]
    assert fwd[:2] == ["ssh", "-o"] and "-O" in fwd and "forward" in fwd
    assert "7860:rlab2:7860" in fwd and fwd[-1] == "abc123@ilab1.cs.rutgers.edu"
    assert "http://localhost:7860" in capsys.readouterr().out


def test_tunnel_explains_a_job_that_is_not_running(monkeypatch):
    helper = load_helper()
    monkeypatch.setattr(helper.Cluster, "_run", lambda self, argv, **kw: subprocess.CompletedProcess(
        argv, 0, stdout="__finsight_output__\nPENDING (AssocGrpNodeLimit)\n", stderr=""))
    with pytest.raises(SystemExit) as e:
        helper.main(["tunnel", "1550001"])
    assert "PENDING" in str(e.value)


def test_connect_replaces_a_master_that_lost_the_cluster(monkeypatch, tmp_path, capsys):
    """-O check passes (the local process runs) but commands fail: close it and log in again."""
    helper = load_helper()
    monkeypatch.setattr(helper, "CONTROL_PATH", str(tmp_path / "cm-finsight-%C"))
    monkeypatch.setattr(helper.sys.stdin, "isatty", lambda: True)
    probes, calls = [255, 0], []

    def run(argv, input=None, text=True, check=True, stdout=None, stderr=None, timeout=None):
        calls.append(argv)
        if "-G" in argv:
            return subprocess.CompletedProcess(argv, 0, stdout=f"controlpath {tmp_path}/cm-finsight-x\n", stderr="")
        if argv[-1] == "true":
            return subprocess.CompletedProcess(argv, probes.pop(0), stdout="", stderr="")
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(helper.subprocess, "run", run)
    helper.main(["--user", "abc123", "connect"])
    out = capsys.readouterr().out
    assert "Closed an earlier connection that had stopped working" in out
    assert "Connected to abc123@ilab1.cs.rutgers.edu" in out
    assert any("exit" in argv for argv in calls)
    login = next(argv for argv in calls if "ControlMaster=yes" in argv)
    assert "ServerAliveInterval=30" in login


def test_a_hung_probe_counts_as_no_connection(monkeypatch):
    helper = load_helper()

    def run(argv, **kw):
        if argv[-1] == "true":
            raise subprocess.TimeoutExpired(argv, kw.get("timeout"))
        return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")

    monkeypatch.setattr(helper.subprocess, "run", run)
    c = helper.Cluster("ilab1.cs.rutgers.edu", "abc123", None)
    assert helper.master_alive(c) and not helper.master_alive(c, probe=True)


def test_live_can_write_to_another_folder_for_a_second_adapter(capsys, monkeypatch):
    helper = load_helper()
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@example.com")
    helper.main(["--dry-run", "submit", "live", "--live-dir", "results/live_a100_v2",
                 "--adapter", "outputs/finsight-earnings-v2/final"])
    out = capsys.readouterr().out
    assert "--live-dir results/live_a100_v2 backfill" in out and "LIVE_DIR=results/live_a100_v2" in out
    assert "ADAPTER=outputs/finsight-earnings-v2/final" in out
    helper.main(["--dry-run", "score-live", "--live-dir", "results/live_a100_v2"])
    out = capsys.readouterr().out
    assert "--live-dir results/live_a100_v2 score" in out and "results/live_a100_v2/SUMMARY.md" in out
    with pytest.raises(SystemExit):
        helper.main(["--dry-run", "score-live", "--live-dir", "../elsewhere; rm -rf ~"])


def test_build_null_runs_in_the_background_on_the_login_node(capsys, monkeypatch):
    helper = load_helper()
    monkeypatch.setenv("SEC_USER_AGENT", "Jane Doe jane@example.com")
    seen = {}
    real_run = helper.Cluster._run

    def spy(self, argv, **kw):
        seen["stdin"] = kw.get("stdin")
        return real_run(self, argv, **kw)

    monkeypatch.setattr(helper.Cluster, "_run", spy)
    helper.main(["--dry-run", "build-null"])
    out = capsys.readouterr().out
    assert seen["stdin"] == "Jane Doe jane@example.com\n" and "jane@example.com" not in out
    assert "setsid nohup python -u -m finsight.earnings --null-revenue --base data/earnings --out data/earnings_v2" in out
    assert "--until 2026-09-30" in out and "sbatch" not in out
    # a build that is already running is left alone, not started twice
    assert out.index("already-running") < out.index("setsid nohup")
    helper.main(["--dry-run", "build-null", "--log"])
    out = capsys.readouterr().out
    assert "finsight-build-null.out" in out and "still running" in out
    with pytest.raises(SystemExit):
        helper.main(["--dry-run", "build-null", "--until", "soon"])


def test_v2_training_evaluates_both_adapters_on_the_bank_releases():
    import yaml

    cfg = yaml.safe_load((ROOT / "configs/earnings_v2_a100.yaml").read_text())
    v1 = yaml.safe_load((ROOT / "configs/earnings_a100.yaml").read_text())
    same = {k for k in v1 if k not in ("data_dir", "output_dir", "loss_curve")}
    assert {k: cfg[k] for k in same} == {k: v1[k] for k in same}   # only the data changes
    assert cfg["data_dir"] == "data/earnings_v2" and cfg["eval_out_dir"] == "results/compare_v2"
    job = (ROOT / "slurm/train_a100.sbatch").read_text()
    assert '--data-dir "$data_dir" --out-dir "$eval_dir"' in job and "--sets earnings_null" in job


def test_build_null_running_check_finds_the_build_but_not_the_shell_that_asks(tmp_path):
    """The check runs inside a login shell whose own command line contains the build command; it must not match."""
    import shutil
    import subprocess
    import sys
    import time

    helper = load_helper()
    if not shutil.which("pgrep") or not shutil.which("bash"):
        pytest.skip("needs pgrep")
    check = helper.BUILD_NULL_RUNNING
    script = f"if {check}; then echo yes; else echo no; fi  # python -u -m finsight.earnings --null-revenue"
    assert subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.strip() == "no"
    (tmp_path / "finsight").mkdir()
    (tmp_path / "finsight" / "__init__.py").write_text("")
    (tmp_path / "finsight" / "earnings.py").write_text("import time\ntime.sleep(5)\n")
    proc = subprocess.Popen(["python", "-u", "-m", "finsight.earnings", "--null-revenue"],
                            executable=sys.executable, cwd=tmp_path)
    try:
        time.sleep(0.3)
        assert subprocess.run(["bash", "-c", script], capture_output=True, text=True).stdout.strip() == "yes"
    finally:
        proc.kill()
