#!/usr/bin/env python3
"""Run FinSight training on the Rutgers CS GPU cluster (Slurm) from your laptop. Steps in docs/RUTGERS.md.

You log in once, in your own terminal (password and Duo stay with you). Every other command reuses that
connection without prompting, which is what lets Claude Code drive the rest:

    export RUTGERS_NETID=abc123                      # your NetID; optional if ~/.ssh/config already has it
    python scripts/rutgers.py connect                # YOU run this: password + Duo, connection kept for 8 hours
    python scripts/rutgers.py push --data ~/Downloads/earnings
    python scripts/rutgers.py setup env              # training venv on the login node, about 10 minutes
    python scripts/rutgers.py download               # Mistral-7B into the cluster cache; reads HF_TOKEN from your env
    python scripts/rutgers.py gpus                   # GPU type names, to check that a100 is the right one
    python scripts/rutgers.py submit train           # prints the job id
    python scripts/rutgers.py submit compare         # base and RAG baselines on the same 100 test releases
    python scripts/rutgers.py submit demo            # the demo page on an A100; then `tunnel JOBID` to open it
    python scripts/rutgers.py submit live            # answer real releases from EDGAR (SEC_USER_AGENT)
    python scripts/rutgers.py score-live             # then score them against later filings
    python scripts/rutgers.py wait JOBID             # polls squeue until the job ends, then shows the log tail
    python scripts/rutgers.py fetch                  # adapter, summary, loss curve and eval results back to your laptop

Nothing here stores a password or a token. HF_TOKEN goes to the login node over the SSH connection's stdin,
for the one download command, and is never written to a file or put on a command line.
Add --dry-run before the command to print what would run without connecting.
"""

from __future__ import annotations

import argparse
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CONTROL_PATH = os.path.expanduser("~/.ssh/cm-finsight-%C")
DEFAULT_HOST = "ilab1.cs.rutgers.edu"
DEFAULT_ROOT = "/common/users/$USER/finsight"   # expanded on the cluster; override with FINSIGHT_ROOT
# Not copied up: local data, model outputs, results and caches. Data goes up only through --data.
PUSH_EXCLUDES = [".git/", "data/", "outputs/", "results/", "slurm-logs/", "logs/", "live/", "site/",
                 ".venv/", "venv/", "__pycache__/", ".pytest_cache/", ".ipynb_checkpoints/", "*.pyc"]
DATA_FILES = ("train.jsonl", "val.jsonl", "test_earnings.jsonl")
JOBS = {"train": "slurm/train_a100.sbatch", "serve-eval": "slurm/serve_eval_a100.sbatch",
        "compare": "slurm/compare_a100.sbatch", "demo": "slurm/demo_a100.sbatch", "live": "slurm/live_a100.sbatch"}
DEMO_PORT = 7860
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
BEGIN_RE = re.compile(r"^(\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}(:\d{2})?)?|now\+\d+(minutes|hours|days)?)$")
COMPARE_SYSTEMS = ("base", "rag")
OUTPUT_MARKER = "__finsight_output__"
SLURM_STATES = {"PENDING", "RUNNING", "CONFIGURING", "COMPLETING", "COMPLETED", "FAILED", "CANCELLED", "TIMEOUT",
                "PREEMPTED", "NODE_FAIL", "OUT_OF_MEMORY", "SUSPENDED", "REQUEUED", "RESIZING", "BOOT_FAIL",
                "DEADLINE", "STOPPED", "SIGNALING", "STAGE_OUT", "REVOKED", "SPECIAL_EXIT", "RESV_DEL_HOLD",
                "REQUEUE_FED", "REQUEUE_HOLD"}


def strip_banner(stdout: str) -> str:
    """What a remote script printed after OUTPUT_MARKER; the login banner comes before it."""
    lines = stdout.splitlines(keepends=True)
    for i in range(len(lines) - 1, -1, -1):
        if lines[i].strip() == OUTPUT_MARKER:
            return "".join(lines[i + 1:])
    return stdout


class Cluster:
    def __init__(self, host: str, user: str | None, root: str | None, dry_run: bool = False):
        self.target = f"{user}@{host}" if user else host
        self.root_setting = root
        self.dry_run = dry_run
        self._root: str | None = None

    # -- ssh plumbing -------------------------------------------------------------------------------------
    def ssh_cmd(self, *, interactive: bool = False) -> list[str]:
        opts = ["-o", f"ControlPath={CONTROL_PATH}"]
        if not interactive:
            # Reuse the connection `connect` opened; fail fast instead of prompting for a password.
            # LogLevel=QUIET keeps ssh's own notices out of output that is parsed (like the job id).
            opts += ["-o", "ControlMaster=no", "-o", "BatchMode=yes", "-o", "LogLevel=QUIET"]
        return ["ssh", *opts]

    def _run(self, argv: list[str], *, stdin: str | None = None, capture: bool = False,
             check: bool = True, show: str | None = None, capture_stderr: bool = False,
             timeout: float | None = None) -> subprocess.CompletedProcess:
        if self.dry_run:
            print("+", show or " ".join(shlex.quote(a) for a in argv))
            return subprocess.CompletedProcess(argv, 0, stdout="", stderr="")
        kw = {"timeout": timeout} if timeout else {}
        try:
            return subprocess.run(argv, input=stdin, text=True, check=check,
                                  stdout=subprocess.PIPE if capture else None,
                                  stderr=subprocess.PIPE if capture_stderr else None, **kw)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess(argv, 255, stdout="", stderr="timed out")
        except subprocess.CalledProcessError as e:
            if e.returncode == 255 and argv[0] == "ssh":
                sys.exit("SSH failed. If the connection expired, run `python scripts/rutgers.py connect` again "
                         "in your own terminal.")
            raise

    def remote(self, script: str, *, stdin: str | None = None, capture: bool = False,
               check: bool = True, quiet: bool = False, timeout: float | None = None) -> subprocess.CompletedProcess:
        """Run a bash script on the login node, with FINSIGHT_ROOT set and the profile loaded.

        The iLab login profile prints a system-info banner on every login shell. With capture=True, stdout holds
        only what the script printed (everything before a marker line is dropped). quiet=True also captures
        stderr, for polls whose banner would otherwise repeat on screen."""
        root = self.root_setting or DEFAULT_ROOT
        marker = f"echo {OUTPUT_MARKER}; " if capture else ""
        full = f'export FINSIGHT_ROOT="{root}"; {marker}{script}'
        argv = [*self.ssh_cmd(), self.target, "bash -lc " + shlex.quote(full)]
        out = self._run(argv, stdin=stdin, capture=capture, check=check, capture_stderr=quiet,
                        show=f"ssh {self.target} {shlex.quote(full)}", timeout=timeout)
        if capture and out.stdout is not None:
            out.stdout = strip_banner(out.stdout)
        return out

    def show(self, script: str) -> subprocess.CompletedProcess:
        """Run a script and print its output without the login banner; errors still reach the screen."""
        out = self.remote(script, capture=True, check=False)
        if out.stdout:
            print(out.stdout, end="" if out.stdout.endswith("\n") else "\n")
        return out

    @property
    def root(self) -> str:
        """FINSIGHT_ROOT with $USER expanded on the cluster (rsync paths need it spelled out)."""
        if self._root is None:
            if self.dry_run:
                self._root = self.root_setting or DEFAULT_ROOT
            else:
                out = self.remote('mkdir -p "$FINSIGHT_ROOT/repo" && echo "$FINSIGHT_ROOT"', capture=True)
                self._root = out.stdout.strip().splitlines()[-1]
        return self._root

    @property
    def repo(self) -> str:
        return f"{self.root}/repo"

    def in_repo(self, script: str) -> str:
        return f'cd "$FINSIGHT_ROOT/repo" && {script}'

    def rsync(self, src: str, dst: str, extra: list[str] | None = None, check: bool = True):
        ssh = " ".join(shlex.quote(a) for a in self.ssh_cmd())
        progress = "-v" if self.dry_run or not _rsync_has_info() else "--info=progress2"
        argv = ["rsync", "-az", progress, "-e", ssh,
                *(extra or []), src, dst]
        return self._run(argv, check=check)


def _rsync_has_info() -> bool:
    try:
        out = subprocess.run(["rsync", "--version"], capture_output=True, text=True).stdout
    except FileNotFoundError:
        sys.exit("rsync is not installed on this computer.")
    first = out.splitlines()[0] if out else ""
    return "version 3" in first


# -- the shared connection ------------------------------------------------------------------------------
def master_alive(c: Cluster, probe: bool = False) -> bool:
    """True when `connect` left a master connection that other commands can reuse.

    `ssh -O check` only asks whether the local master process is running. After the laptop sleeps or changes
    network, that process can outlive its link to the cluster: the check passes and every command fails.
    probe=True also runs a no-op on the cluster through it, with a time limit, to catch that."""
    out = c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "check", c.target],
                 capture=True, capture_stderr=True, check=False)
    if out.returncode != 0 or not probe:
        return out.returncode == 0
    return master_alive_probe(c)


def master_alive_probe(c: Cluster) -> bool:
    """Run a no-op on the cluster through the master, with a time limit."""
    out = c._run([*c.ssh_cmd(), c.target, "true"], capture=True, capture_stderr=True, check=False, timeout=30)
    return out.returncode == 0


def control_sockets(c: Cluster) -> list[Path]:
    """The socket file(s) CONTROL_PATH names for this target.

    `ssh -G` prints the path with %C expanded; an older ssh may leave the token in, and then every
    cm-finsight-* socket is a candidate (only this helper makes them)."""
    out = c._run(["ssh", "-G", "-o", f"ControlPath={CONTROL_PATH}", c.target],
                 capture=True, capture_stderr=True, check=False)
    for line in (out.stdout or "").splitlines():
        key, _, value = line.partition(" ")
        if key.lower() == "controlpath" and value and "%" not in value:
            return [Path(os.path.expanduser(value.strip()))]
    return sorted(Path(CONTROL_PATH).parent.glob("cm-finsight-*"))


def clear_stale_socket(c: Cluster) -> list[Path]:
    """Remove socket files left by a connection that has ended (a reboot, a sleep, an expired session).

    ssh will not start a new master over an existing socket file: it prints "ControlSocket ... already exists,
    disabling multiplexing", logs in without sharing the connection, and every later command fails."""
    removed = []
    for sock in control_sockets(c):
        if sock.name.startswith("cm-finsight-") and sock.exists():
            sock.unlink()
            removed.append(sock)
    return removed


# -- commands ---------------------------------------------------------------------------------------------
def cmd_connect(c: Cluster, args) -> None:
    if not sys.stdin.isatty() and not c.dry_run:
        sys.exit("Run `python scripts/rutgers.py connect` yourself in a terminal: it asks for your password "
                 "and Duo approval, which only you should answer.")
    Path(CONTROL_PATH).parent.mkdir(mode=0o700, exist_ok=True)
    if not c.dry_run:
        running = master_alive(c)
        if running and master_alive_probe(c):
            print(f"Already connected to {c.target}; other commands run without a password.")
            return
        if running:
            # Running but cut off from the cluster (the laptop slept or changed network): close it first.
            c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "exit", c.target],
                   capture=True, capture_stderr=True, check=False)
            print("Closed an earlier connection that had stopped working.")
        for sock in clear_stale_socket(c):
            print(f"Removed a stale connection file from an earlier session: {sock}")
    # ServerAlive: if the link to the cluster dies, the master exits within about two minutes instead of lingering.
    argv = [*c.ssh_cmd(interactive=True), "-o", "ControlMaster=yes", "-o", f"ControlPersist={args.hours}h",
            "-o", "ServerAliveInterval=30", "-o", "ServerAliveCountMax=4", "-fN", c.target]
    c._run(argv)
    if c.dry_run:
        return
    if not master_alive(c, probe=True):
        sys.exit("Logged in, but the shared connection did not start, so other commands would fail.\n"
                 "Run `python scripts/rutgers.py disconnect`, then `rm -f ~/.ssh/cm-finsight-*`, then connect again.")
    print(f"Connected to {c.target}; the connection stays open for {args.hours} hours. "
          "Other commands now run without a password.")


def cmd_check(c: Cluster, args) -> None:
    c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "check", c.target])
    c.show(c.in_repo("bash slurm/setup.sh check") + ' 2>/dev/null || echo "repo not pushed yet"')


def cmd_disconnect(c: Cluster, args) -> None:
    c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "exit", c.target], check=False)


def cmd_push(c: Cluster, args) -> None:
    data = Path(args.data).expanduser() if args.data else None
    if data:
        missing = [f for f in DATA_FILES if not (data / f).exists()]
        if missing:
            sys.exit(f"{data} is missing {', '.join(missing)}; point --data at the folder with the earnings "
                     "dataset (the 'earnings' folder from notebook 01).")
    excludes = [f"--exclude={p}" for p in PUSH_EXCLUDES]
    c.rsync(f"{REPO}/", f"{c.target}:{c.repo}/", excludes)
    if data:
        c.remote('mkdir -p "$FINSIGHT_ROOT/repo/data/earnings"')
        c.rsync(f"{data}/", f"{c.target}:{c.repo}/data/earnings/")
    c.show(c.in_repo("bash slurm/setup.sh check"))


def cmd_setup(c: Cluster, args) -> None:
    c.remote(c.in_repo(f"bash slurm/setup.sh {shlex.quote(args.what)}"))


def cmd_download(c: Cluster, args) -> None:
    token = os.environ.get("HF_TOKEN")
    if not token and not c.dry_run:
        sys.exit("HF_TOKEN is not set in this terminal. Export your Hugging Face read token first "
                 "(export HF_TOKEN=...), then run this again.")
    # The token travels on stdin and lives only in that remote shell's environment.
    c.remote(c.in_repo("IFS= read -r HF_TOKEN; export HF_TOKEN; bash slurm/setup.sh download"),
             stdin=(token or "") + "\n")


def cmd_gpus(c: Cluster, args) -> None:
    c.show('sinfo -o "%25N %10T %40f %30G" | sort -u')


def parse_job_id(stdout: str) -> int | None:
    """The job id from `sbatch --parsable` output ("1234" or "1234;cluster").

    A login shell can print a banner on stdout too (iLab prints a line of dashes), so take the last line that is
    a job id rather than simply the last line."""
    for line in reversed(stdout.splitlines()):
        m = re.fullmatch(r"\s*(\d+)(;\S+)?\s*", line)
        if m:
            return int(m.group(1))
    return None


def sec_user_agent(required: bool, dry_run: bool) -> str:
    """Your name and email for the SEC, from this terminal. They travel on stdin, like HF_TOKEN, so they never sit
    on a command line or in a file on the cluster."""
    ua = os.environ.get("SEC_USER_AGENT", "").strip()
    if required and not ua and not dry_run:
        sys.exit('SEC_USER_AGENT is not set in this terminal. The SEC asks every client for a name and email:\n'
                 '  export SEC_USER_AGENT="Your Name your.email@example.com"\nthen run this again.')
    return ua


READ_UA = "IFS= read -r SEC_USER_AGENT; export SEC_USER_AGENT; "
LIVE_DIR = "results/live_a100"
LIVE_DIR_RE = re.compile(r"^results/[A-Za-z0-9_.-]+$")
LOGIN_PY = 'source slurm/env.sh && source "$TRAIN_VENV/bin/activate" && '


def live_dir(args) -> str:
    d = args.live_dir.strip().rstrip("/")
    if not LIVE_DIR_RE.match(d):
        sys.exit(f"--live-dir takes a folder under results/, like results/live_a100_v2; got {args.live_dir!r}")
    return d


def cmd_submit(c: Cluster, args) -> None:
    env, sbatch_opts, stdin, read_ua, before = [], [], None, "", ""
    if args.begin:
        if not BEGIN_RE.match(args.begin):
            sys.exit(f"--begin takes a cluster-time date or time like 2026-12-03T06:00 or now+2hours; got {args.begin!r}")
        sbatch_opts.append(f"--begin={args.begin}")
    if args.time:
        if not re.match(r"^[0-9:-]+$", args.time):
            sys.exit(f"--time takes a Slurm time limit like 3:00:00; got {args.time!r}")
        sbatch_opts.append(f"--time={args.time}")
    if args.job in ("demo", "live"):
        ua = sec_user_agent(required=args.job == "live", dry_run=c.dry_run)
        if ua:
            stdin, read_ua = ua + "\n", READ_UA
    if args.job == "train":
        env.append(f"CONFIG={shlex.quote(args.config)}")
        env.append(f"RUN_EVAL={0 if args.no_eval else 1}")
    elif args.job == "compare":
        systems = [s.strip() for s in args.systems.split(",") if s.strip()]
        bad = [s for s in systems if s not in COMPARE_SYSTEMS]
        if not systems or bad:
            sys.exit(f"--systems takes {', '.join(COMPARE_SYSTEMS)} (comma-separated); got {args.systems!r}")
        env.append(f"SYSTEMS={shlex.quote(' '.join(systems))}")
    else:
        env.append(f"ADAPTER={shlex.quote(args.adapter)}")
    if args.job == "live":
        # The GPU nodes have no internet, so the login node finds and caches the releases first; the job only
        # answers them. A fetch that fails stops here, before anything is queued.
        dates = [d.strip() for d in args.dates.split(",") if d.strip()]
        if not dates or not all(DATE_RE.match(d) for d in dates):
            sys.exit(f"--dates takes past days like 2026-10-28,2026-10-29; got {args.dates!r}")
        out_dir = live_dir(args)
        env.append(f"LIVE_DIR={out_dir}")
        fetch = " && ".join(f"python -m finsight.live --live-dir {out_dir} backfill --date {d} --fetch-only"
                            for d in dates)
        before = f"( {LOGIN_PY}{fetch} ) && "
        if not c.dry_run:
            print(f"Finding the earnings releases filed on {', '.join(dates)} (on the login node, a few minutes)...")
    opts = "".join(f"{o} " for o in sbatch_opts)
    script = c.in_repo(f"mkdir -p slurm-logs && {read_ua}{before}{' '.join(env)} sbatch --parsable {opts}"
                       f"-G {shlex.quote(args.gpu)} {JOBS[args.job]}")
    out = c.remote(script, capture=True, check=False, stdin=stdin)
    if not c.dry_run:
        job_id = parse_job_id(out.stdout)
        if args.job == "live":  # what the login node found, without the job id line
            for line in out.stdout.strip().splitlines():
                if not re.fullmatch(r"\s*\d+(;\S+)?\s*", line):
                    print(line)
        if out.returncode != 0 or job_id is None:
            # sbatch's own error is already on screen (stderr is not captured); show what came back on stdout too.
            if out.stdout.strip() and args.job != "live":
                print(out.stdout.strip())
            sys.exit(f"sbatch did not submit the {args.job} job (exit code {out.returncode}); see the error above.")
        print(f"submitted {args.job} as job {job_id}")
        if args.job == "demo":
            print(f"  once the log says 'Demo is up':  python scripts/rutgers.py tunnel {job_id}")
            print(f"  log:       python scripts/rutgers.py logs {job_id}")
            print(f"  stop it:   python scripts/rutgers.py cancel {job_id}")
            return
        print(f"  watch it:  python scripts/rutgers.py wait {job_id}")
        print(f"  log:       python scripts/rutgers.py logs {job_id}")
        if args.job == "live":
            again = "" if args.live_dir == LIVE_DIR else f" --live-dir {args.live_dir}"
            print(f"  once it has finished:  python scripts/rutgers.py score-live{again}, "
                  "then python scripts/rutgers.py fetch")


def cmd_score_live(c: Cluster, args) -> None:
    """Score the live job's answers on the login node, which can reach the SEC, and build the page and summary."""
    ua = sec_user_agent(required=True, dry_run=c.dry_run)
    d = live_dir(args)
    # Companies count as seen in training if any adapter trained on them (v2 adds banks to the v1 data).
    train = "data/earnings/train.jsonl data/earnings/val.jsonl"
    train += " $(ls data/earnings_v2/train.jsonl data/earnings_v2/val.jsonl 2>/dev/null)"
    script = c.in_repo(
        f"{READ_UA}{LOGIN_PY}"
        f"python -m finsight.live --live-dir {d} score && "
        f"python -m finsight.dashboard --live {d} --out {d}/site && "
        f"python scripts/live_summary.py {d} --train {train}"
        f" | tee {d}/SUMMARY.md")
    out = c.remote(script, capture=True, check=False, stdin=(ua + "\n") if ua else None)
    if c.dry_run:
        return
    if out.stdout.strip():
        print(out.stdout.strip())
    if out.returncode != 0:
        sys.exit(f"scoring stopped (exit code {out.returncode}); see the error above.")
    print("Scored. Copy everything to this Mac with:  python scripts/rutgers.py fetch")


BUILD_NULL_LOG = "slurm-logs/finsight-build-null.out"
# Matches the build's own python process (its command line starts with python), not the login shell that
# started it or checks on it, whose command line only contains this text further along.
BUILD_NULL_RUNNING = """pgrep -u "$(id -u)" -f '^python[0-9.]* (-u )?-m finsight[.]earnings --null-revenue' >/dev/null"""


def cmd_build_null(c: Cluster, args) -> None:
    """Build data/earnings_v2 on the login node (it needs the SEC, which the GPU nodes can't reach): the training
    data plus releases from companies that file no total revenue. It runs in the background, so a dropped
    connection doesn't stop it; --log shows how far it got."""
    if args.log:
        c.show(c.in_repo(f'if {BUILD_NULL_RUNNING}; then echo "build-null: still running"; '
                         f'else echo "build-null: not running"; fi; '
                         f'if [ -f {BUILD_NULL_LOG} ]; then tail -n {int(args.lines)} {BUILD_NULL_LOG}; '
                         f'else echo "not started yet: run build-null first"; fi'))
        return
    if not DATE_RE.match(args.until):
        sys.exit(f"--until takes a day like 2026-09-30; got {args.until!r}")
    ua = sec_user_agent(required=True, dry_run=c.dry_run)
    # -u: print progress as it happens, so --log shows how far it got rather than nothing until the end.
    cmd = (f"python -u -m finsight.earnings --null-revenue --base data/earnings --out data/earnings_v2 "
           f"--companies {int(args.companies)} --until {args.until} --per-company {int(args.per_company)}")
    # A build already running would be writing the same files: leave it alone and say so.
    # setsid detaches the build from this ssh session, and the time limit means this command returns either way.
    script = c.in_repo(f"mkdir -p slurm-logs && if {BUILD_NULL_RUNNING}; then echo already-running; exit 0; fi; "
                       f"{READ_UA}{LOGIN_PY}"
                       f"setsid nohup {cmd} > {BUILD_NULL_LOG} 2>&1 < /dev/null & echo started")
    out = c.remote(script, capture=True, check=False, stdin=(ua + "\n") if ua else None, timeout=60)
    if c.dry_run:
        return
    if "already-running" in (out.stdout or ""):
        print("A build is already running on the login node; this one was not started.\n"
              "  progress:  python scripts/rutgers.py build-null --log")
        return
    print("Building data/earnings_v2 on the login node in the background; it keeps going if the connection drops.")
    print("  progress:  python scripts/rutgers.py build-null --log")
    print("  done when it says \"not running\" and the log ends with the stats, including null_revenue_examples")


def cmd_status(c: Cluster, args) -> None:
    if args.job_id:
        c.show(f"squeue -j {int(args.job_id)} -o '%.10i %.20j %.8T %.10M %.6D %R'; "
               f"sacct -j {int(args.job_id)} -X -o JobID,JobName%20,State,Elapsed,ExitCode,AllocTRES%40")
    else:
        c.show("squeue -u $USER -o '%.10i %.20j %.8T %.10M %.6D %R'")


def _job_log(job_id: int) -> str:
    return f'ls -t "$FINSIGHT_ROOT"/repo/slurm-logs/*-{job_id}.out 2>/dev/null | head -1'


def cmd_logs(c: Cluster, args) -> None:
    job = int(args.job_id)
    c.show(f'f=$({_job_log(job)}); if [ -n "$f" ]; then tail -n {int(args.lines)} "$f"; '
           f'else echo "no log yet for job {job} (still pending?)"; fi')


def job_state(stdout: str | None) -> str:
    """A Slurm state word (PENDING, RUNNING, COMPLETED, CANCELLED by ...) from squeue/sacct output, or ''."""
    for line in (stdout or "").splitlines():
        words = line.split()
        if words and words[0] in SLURM_STATES:
            return words[0]
    return ""


SSH_FAILED = 255  # ssh's own exit code when it can't reach the host or the shared connection is gone
SSH_RETRIES = 3


def lost_connection(job: int, last: str | None) -> None:
    where = f" It was {last} when the connection dropped." if last else ""
    sys.exit(f"Lost the connection to the cluster while waiting. Job {job} keeps going on its own.{where}\n"
             f"Check on it later with `python scripts/rutgers.py connect`, then "
             f"`python scripts/rutgers.py status {job}`.")


def poll(c: Cluster, script: str, job: int, last: str | None, every: float) -> subprocess.CompletedProcess:
    """Run a status query, riding out a brief network hiccup; stop with a clear message if the connection is gone.

    An ssh failure used to look like an empty squeue (a job that had left the queue), so wait reported
    "ended: UNKNOWN" for a job that was still pending."""
    for attempt in range(SSH_RETRIES):
        out = c.remote(script, capture=True, check=False, quiet=True)
        if c.dry_run or out.returncode != SSH_FAILED:
            return out
        if not master_alive(c):
            break
        time.sleep(min(every, 10))
    lost_connection(job, last)


def cmd_wait(c: Cluster, args) -> None:
    job = int(args.job_id)
    last = None
    while True:
        out = poll(c, f"squeue -h -j {job} -o %T 2>/dev/null", job, last, args.every)
        state = job_state(out.stdout)
        if c.dry_run:
            break
        if not state:
            break
        if state != last:
            print(f"{time.strftime('%H:%M:%S')} job {job}: {state}", flush=True)
            last = state
        time.sleep(args.every)
    final = poll(c, f"sacct -j {job} -X -n -o State%20", job, last, args.every)
    state = job_state(final.stdout) or "UNKNOWN"
    if state == "UNKNOWN":  # no accounting on this cluster: the job scripts end their log with "done:"
        log = c.remote(f'f=$({_job_log(job)}); tail -n 1 "$f" 2>/dev/null', capture=True, check=False, quiet=True)
        state = "COMPLETED" if (log.stdout or "").startswith("done:") else "UNKNOWN"
    print(f"job {job} ended: {state}")
    args.lines = 40
    cmd_logs(c, args)
    if not c.dry_run and state != "COMPLETED":
        sys.exit(1)


def cmd_cancel(c: Cluster, args) -> None:
    c.remote(f"scancel {int(args.job_id)}")


def cmd_tunnel(c: Cluster, args) -> None:
    """Forward localhost:PORT on this laptop to the demo job's node, over the connection `connect` opened."""
    port = int(args.port)
    if c.dry_run:
        node = "NODE"
    else:
        out = c.remote(f"squeue -h -j {int(args.job_id)} -o '%T %N'", capture=True, check=False, quiet=True)
        fields = out.stdout.split()
        if len(fields) < 2 or fields[0] != "RUNNING":
            state = fields[0] if fields else "not in the queue (it has ended)"
            sys.exit(f"Job {args.job_id} is {state}, so there is nothing to open yet. "
                     f"Check it with: python scripts/rutgers.py status {args.job_id}")
        node = fields[1]
    spec = f"{port}:{node}:{port}"
    if args.stop:
        c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "cancel", "-L", spec, c.target], check=False)
        print(f"Stopped forwarding localhost:{port}.")
        return
    r = c._run(["ssh", "-o", f"ControlPath={CONTROL_PATH}", "-O", "forward", "-L", spec, c.target], check=False)
    if r.returncode != 0:
        sys.exit("Could not forward the port. If the connection expired, run `python scripts/rutgers.py connect` "
                 f"again; if localhost:{port} is taken on this laptop, add --port with another number.")
    print(f"Open http://localhost:{port} in your browser (job {args.job_id} on {node}). "
          f"Only this laptop can see it. Stop with: python scripts/rutgers.py tunnel {args.job_id} --stop")


def cmd_fetch(c: Cluster, args) -> None:
    run = args.run.strip("/")
    local = REPO / run
    local.mkdir(parents=True, exist_ok=True)
    # final/ adapter (~160 MB), training_summary.json, train_config.yaml; checkpoints only on request.
    extra = [] if args.checkpoints else ["--exclude=checkpoint-*/"]
    c.rsync(f"{c.target}:{c.repo}/{run}/", f"{local}/", extra)
    # Results the jobs write; any that a job didn't produce are skipped.
    for rel in ("results/compare_a100/", "results/loss_curve_earnings_a100.png", "results/ci_baseline_a100.json",
                "results/ci_sample_a100.jsonl", "results/latency_vllm_a100.json", "results/live_a100/",
                "results/compare_v2/", "results/loss_curve_earnings_v2.png", "results/live_a100_v2/",
                "data/earnings_v2/stats.json",
                "slurm-logs/"):
        dst = REPO / rel
        (dst if rel.endswith("/") else dst.parent).mkdir(parents=True, exist_ok=True)
        c.rsync(f"{c.target}:{c.repo}/{rel}", f"{dst}/" if rel.endswith("/") else str(dst), check=False)
    if not c.dry_run:
        print(f"adapter: {local / 'final'}")
        summary = local / "training_summary.json"
        if summary.exists():
            import json

            s = json.loads(summary.read_text())
            print({k: v for k, v in s.items() if k != "log_history"})


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default=os.environ.get("RUTGERS_HOST", DEFAULT_HOST),
                    help="login node (iLab1-4 or rLab hosts); env RUTGERS_HOST")
    ap.add_argument("--user", default=os.environ.get("RUTGERS_NETID"), help="your NetID; env RUTGERS_NETID")
    ap.add_argument("--root", default=os.environ.get("FINSIGHT_ROOT"),
                    help=f"where everything goes on the cluster (default {DEFAULT_ROOT}); env FINSIGHT_ROOT")
    ap.add_argument("--dry-run", action="store_true", help="print the commands instead of running them")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("connect", help="log in once (password + Duo, in your terminal)")
    p.add_argument("--hours", type=int, default=8)
    p.set_defaults(fn=cmd_connect)
    sub.add_parser("check", help="is the connection up; what is on the cluster").set_defaults(fn=cmd_check)
    sub.add_parser("disconnect", help="close the shared connection").set_defaults(fn=cmd_disconnect)
    p = sub.add_parser("push", help="copy the repo (and optionally the dataset) to the cluster")
    p.add_argument("--data", help="local folder with train.jsonl, val.jsonl, test_earnings.jsonl")
    p.set_defaults(fn=cmd_push)
    p = sub.add_parser("setup", help="create environments on the login node")
    p.add_argument("what", choices=["env", "serve-env", "demo-env", "check"])
    p.set_defaults(fn=cmd_setup)
    sub.add_parser("download", help="cache Mistral-7B on the cluster (HF_TOKEN from your env)").set_defaults(
        fn=cmd_download)
    sub.add_parser("gpus", help="list nodes and GPU type names").set_defaults(fn=cmd_gpus)
    p = sub.add_parser("submit", help="sbatch a job")
    p.add_argument("job", choices=sorted(JOBS))
    p.add_argument("--gpu", default=os.environ.get("RUTGERS_GPU", "a100:1"), help="value for sbatch -G")
    p.add_argument("--config", default="configs/earnings_a100.yaml")
    p.add_argument("--no-eval", action="store_true", help="train only, skip the 100-release test run")
    p.add_argument("--adapter", default="outputs/finsight-earnings-a100/final")
    p.add_argument("--systems", default="base,rag",
                   help="compare job only: base and/or rag, comma-separated (default both)")
    p.add_argument("--dates", default="2026-10-28,2026-10-29",
                   help="live job only: past days, comma-separated (default two late-October days)")
    p.add_argument("--live-dir", default=LIVE_DIR, help=f"live job only: where the log goes (default {LIVE_DIR})")
    p.add_argument("--begin", default=None, help="start no earlier than this cluster time, e.g. 2026-12-03T06:00")
    p.add_argument("--time", default=None, help="job time limit, e.g. 4:00:00 (the job script sets a default)")
    p.set_defaults(fn=cmd_submit)
    p = sub.add_parser("score-live", help="score the live job's answers on the login node (SEC_USER_AGENT)")
    p.add_argument("--live-dir", default=LIVE_DIR, help=f"default {LIVE_DIR}")
    p.set_defaults(fn=cmd_score_live)
    p = sub.add_parser("build-null", help="build data/earnings_v2 with bank releases on the login node (SEC_USER_AGENT)")
    p.add_argument("--companies", type=int, default=1500, help="largest N companies to scan for banks and the like")
    p.add_argument("--until", default="2026-09-30", help="only releases filed by this day (keeps the live days out)")
    p.add_argument("--per-company", type=int, default=3)
    p.add_argument("--log", action="store_true", help="show how far the build got")
    p.add_argument("-n", "--lines", type=int, default=30)
    p.set_defaults(fn=cmd_build_null)
    p = sub.add_parser("tunnel", help="open a running demo job on this laptop at http://localhost:7860")
    p.add_argument("job_id", type=int)
    p.add_argument("--port", default=DEMO_PORT, type=int)
    p.add_argument("--stop", action="store_true", help="stop forwarding")
    p.set_defaults(fn=cmd_tunnel)
    p = sub.add_parser("status", help="squeue / sacct")
    p.add_argument("job_id", nargs="?", type=int, help="the number submit printed")
    p.set_defaults(fn=cmd_status)
    p = sub.add_parser("logs", help="tail a job's log")
    p.add_argument("job_id", type=int, help="the number submit printed, e.g. 123456")
    p.add_argument("-n", "--lines", type=int, default=60)
    p.set_defaults(fn=cmd_logs)
    p = sub.add_parser("wait", help="poll until the job ends")
    p.add_argument("job_id", type=int, help="the number submit printed, e.g. 123456")
    p.add_argument("--every", type=int, default=120, help="seconds between checks")
    p.set_defaults(fn=cmd_wait)
    p = sub.add_parser("cancel", help="scancel a job")
    p.add_argument("job_id", type=int, help="the number submit printed, e.g. 123456")
    p.set_defaults(fn=cmd_cancel)
    p = sub.add_parser("fetch", help="copy the trained adapter and results back")
    p.add_argument("--run", default="outputs/finsight-earnings-a100")
    p.add_argument("--checkpoints", action="store_true", help="also copy intermediate checkpoints")
    p.set_defaults(fn=cmd_fetch)

    args = ap.parse_args(argv)
    args.fn(Cluster(args.host, args.user, args.root, dry_run=args.dry_run), args)


if __name__ == "__main__":
    main()
