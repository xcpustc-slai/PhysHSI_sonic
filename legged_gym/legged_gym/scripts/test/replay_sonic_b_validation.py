#!/usr/bin/env python3
"""Launch a non-headless MuJoCo replay for the validated Sonic B chain.

This script is for *visual* replay in the Sonic MuJoCo simulator.
It does not draw error plots. Instead, it:

1. Selects the best-matching reference motion from the B-validation candidate CSV.
2. Creates a temporary motion-data root containing only that motion.
3. Launches the MuJoCo simulator (Terminal 1 equivalent).
4. Launches the Sonic deploy stack (Terminal 2 equivalent).
5. Automatically sends the keyboard shortcuts to start control and play motion.

The MuJoCo viewer is still a real GUI window. In the common Sonic workflow,
you should click the viewer once and press `9` when prompted so the robot drops
to the ground before playback.
"""

import argparse
import csv
import os
import pty
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path


DEFAULT_SONIC_ROOT = Path("/home/xcp/workspace/GR00T-WholeBodyControl")
DEFAULT_TEST_ROOT = Path("/home/xcp/workspace/PhysHSI-main/legged_gym/legged_gym/scripts/test")
DEFAULT_CANDIDATE_CSV = DEFAULT_TEST_ROOT / "sonic_encoder_decoder_validation_candidates.csv"
DEFAULT_REFERENCE_ROOT = DEFAULT_SONIC_ROOT / "gear_sonic_deploy" / "reference" / "example"
DEFAULT_REPLAY_ROOT = DEFAULT_TEST_ROOT / "sonic_b_replay_motion_root"
READY_PATTERNS = {
    "confirm_prompt": "Proceed with deployment?",
    "keyboard_ready": "Initialized keyboard input interface",
    "init_done": "Init Done",
    "playing_motion": "Playing motion ",
}


def parse_args():
    parser = argparse.ArgumentParser(description="Replay B validation in non-headless MuJoCo.")
    parser.add_argument("--sonic-root", default=str(DEFAULT_SONIC_ROOT), help="Path to GR00T-WholeBodyControl root.")
    parser.add_argument("--reference-root", default=str(DEFAULT_REFERENCE_ROOT), help="Reference motion root.")
    parser.add_argument("--candidate-csv", default=str(DEFAULT_CANDIDATE_CSV), help="B validation candidate CSV.")
    parser.add_argument("--motion-name", default="", help="Override the motion selected from candidate CSV.")
    parser.add_argument("--replay-root", default=str(DEFAULT_REPLAY_ROOT), help="Temporary motion-data root to build.")
    parser.add_argument("--sim-python", default="", help="Optional explicit simulator python path. Defaults to .venv_sim/bin/python.")
    parser.add_argument("--deploy-input-type", default="keyboard", choices=["keyboard", "manager"], help="Deploy input interface.")
    parser.add_argument("--start-delay", type=float, default=0.3, help="Seconds to wait before the first `]` after ready.")
    parser.add_argument("--play-delay", type=float, default=0.3, help="Seconds to wait between the last `]` and the first `T`.")
    parser.add_argument("--ready-timeout", type=float, default=180.0, help="Max seconds to wait for Sonic deploy to print `Init Done`.")
    parser.add_argument("--key-retries", type=int, default=5, help="How many times to resend `]` and `T` as a safeguard.")
    parser.add_argument("--key-interval", type=float, default=0.5, help="Seconds between repeated key sends.")
    parser.add_argument("--auto-after-ready", action="store_true", help="Do not wait for Enter after `Init Done`; continue automatically.")
    parser.add_argument("--no-auto-start", action="store_true", help="Do not automatically send `]`.")
    parser.add_argument("--no-auto-play", action="store_true", help="Do not automatically send `T`.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands and exit without launching processes.")
    return parser.parse_args()


def read_best_motion_name(candidate_csv):
    with open(candidate_csv, "r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Candidate CSV is empty: {candidate_csv}")
    return rows[0]["motion_name"]


def prepare_replay_motion_root(reference_root, motion_name, replay_root):
    reference_root = Path(reference_root).resolve()
    replay_root = Path(replay_root).resolve()
    motion_dir = reference_root / motion_name
    if not motion_dir.exists():
        raise FileNotFoundError(f"Reference motion does not exist: {motion_dir}")

    if replay_root.exists():
        shutil.rmtree(replay_root)
    replay_root.mkdir(parents=True, exist_ok=True)

    link_path = replay_root / motion_name
    try:
        os.symlink(motion_dir, link_path, target_is_directory=True)
    except OSError:
        shutil.copytree(motion_dir, link_path)

    return motion_dir, replay_root


def pump_pty_output(master_fd, prefix, stop_event):
    while not stop_event.is_set():
        try:
            data = os.read(master_fd, 4096)
        except OSError:
            break
        if not data:
            break
        sys.stdout.buffer.write(prefix + data)
        sys.stdout.buffer.flush()


def send_key(master_fd, key):
    os.write(master_fd, key.encode("utf-8"))


def send_text(master_fd, text):
    os.write(master_fd, text.encode("utf-8"))


class DeployOutputMonitor:
    def __init__(self, master_fd, prefix):
        self.master_fd = master_fd
        self.prefix = prefix
        self.stop_event = threading.Event()
        self.thread = None
        self.events = {name: threading.Event() for name in READY_PATTERNS}
        self._search_buffer = ""
        self._lock = threading.Lock()

    def _pump(self):
        while not self.stop_event.is_set():
            try:
                data = os.read(self.master_fd, 4096)
            except OSError:
                break
            if not data:
                break
            sys.stdout.buffer.write(self.prefix + data)
            sys.stdout.buffer.flush()
            text = data.decode("utf-8", errors="replace")
            with self._lock:
                self._search_buffer = (self._search_buffer + text)[-32768:]
                for name, pattern in READY_PATTERNS.items():
                    if pattern in self._search_buffer:
                        self.events[name].set()

    def start(self):
        self.thread = threading.Thread(target=self._pump, daemon=True)
        self.thread.start()

    def wait_for(self, name, timeout):
        return self.events[name].wait(timeout=timeout)

    def stop(self):
        self.stop_event.set()
        if self.thread is not None:
            self.thread.join(timeout=1.0)


def launch_deploy_with_pty(cmd, cwd):
    master_fd, slave_fd = pty.openpty()
    proc = subprocess.Popen(
        cmd,
        cwd=str(cwd),
        stdin=slave_fd,
        stdout=slave_fd,
        stderr=slave_fd,
        start_new_session=True,
        close_fds=True,
    )
    os.close(slave_fd)
    return proc, master_fd


def terminate_process_tree(proc):
    if proc is None or proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except ProcessLookupError:
        return


def main():
    args = parse_args()

    sonic_root = Path(args.sonic_root).resolve()
    deploy_root = sonic_root / "gear_sonic_deploy"
    sim_python = Path(args.sim_python).resolve() if args.sim_python else (sonic_root / ".venv_sim" / "bin" / "python")
    if not sim_python.exists():
        raise FileNotFoundError(f"Simulator python not found: {sim_python}")

    motion_name = args.motion_name or read_best_motion_name(args.candidate_csv)
    motion_dir, replay_root = prepare_replay_motion_root(args.reference_root, motion_name, args.replay_root)

    sim_cmd = [str(sim_python), "gear_sonic/scripts/run_sim_loop.py"]
    deploy_cmd = [
        "bash",
        "deploy.sh",
        "sim",
        "--input-type",
        args.deploy_input_type,
        "--motion-data",
        str(replay_root),
    ]

    print("Selected motion:", motion_name)
    print("Reference motion directory:", motion_dir)
    print("Replay motion-data root:", replay_root)
    print("Simulator command:", " ".join(sim_cmd))
    print("Deploy command:", " ".join(deploy_cmd))
    print("")
    print("Replay note:")
    print("  After the MuJoCo viewer appears, click the viewer window and press `9` once.")
    print("  The script will then auto-send `]` and `T` to the deploy process unless disabled.")
    print("")

    if args.dry_run:
        return

    sim_proc = None
    deploy_proc = None
    master_fd = None
    monitor = None

    try:
        sim_proc = subprocess.Popen(sim_cmd, cwd=str(sonic_root), start_new_session=True)
        print(f"[launch] MuJoCo simulator PID={sim_proc.pid}")

        deploy_proc, master_fd = launch_deploy_with_pty(deploy_cmd, deploy_root)
        print(f"[launch] Sonic deploy PID={deploy_proc.pid}")

        monitor = DeployOutputMonitor(master_fd, b"[deploy] ")
        monitor.start()

        confirm_seen = monitor.wait_for("confirm_prompt", timeout=30.0)
        if confirm_seen:
            print("[auto] detected deploy confirmation prompt; sending `Y`")
            send_text(master_fd, "Y\n")
        else:
            print("[auto] did not observe deploy confirmation prompt within 30s; continuing")

        if args.deploy_input_type == "keyboard":
            print(f"[ready] waiting up to {args.ready_timeout:.1f}s for `Init Done` from Sonic deploy")
            keyboard_seen = monitor.wait_for("keyboard_ready", timeout=min(args.ready_timeout, 20.0))
            if keyboard_seen:
                print("[ready] keyboard input interface is initialized")
            else:
                print("[ready] did not observe keyboard-init print; continuing to wait for `Init Done`")

            init_done_seen = monitor.wait_for("init_done", timeout=args.ready_timeout)
            if init_done_seen:
                print("[ready] deploy reached `Init Done` and should now be in WAIT_FOR_CONTROL")
            else:
                print("[ready] did not observe `Init Done`; continuing anyway")

            if not args.auto_after_ready:
                print("")
                print("Next step in the MuJoCo window:")
                print("  1. Click the viewer window")
                print("  2. Press `9` once so the robot drops")
                print("  3. Come back here and press Enter to start control/playback")
                input("[ready] Press Enter here when you are ready to start playback...")
                print("")

        if not args.no_auto_start:
            time.sleep(args.start_delay)
            print(f"[auto] sending `]` up to {args.key_retries} time(s) until control starts")
            for idx in range(args.key_retries):
                send_key(master_fd, "]")
                print(f"[auto] sent `]` ({idx + 1}/{args.key_retries})")
                time.sleep(args.key_interval)

        if not args.no_auto_play:
            time.sleep(args.play_delay)
            print(f"[auto] sending `T` up to {args.key_retries} time(s) until playback starts")
            playing_seen = False
            for idx in range(args.key_retries):
                send_key(master_fd, "T")
                print(f"[auto] sent `T` ({idx + 1}/{args.key_retries})")
                playing_seen = monitor.wait_for("playing_motion", timeout=args.key_interval)
                if playing_seen:
                    print("[auto] observed `Playing motion ...` from Sonic deploy")
                    break
            if not playing_seen:
                print("[auto] did not observe `Playing motion ...`; if the robot is still idle, click the MuJoCo window, press `9`, then press `T` manually in the deploy terminal")

        print("")
        print("Replay is running.")
        print("Stop with Ctrl+C in this terminal. The script will terminate both child processes.")

        while True:
            sim_rc = sim_proc.poll()
            deploy_rc = deploy_proc.poll()
            if sim_rc is not None:
                print(f"[exit] simulator exited with code {sim_rc}")
                break
            if deploy_rc is not None:
                print(f"[exit] deploy exited with code {deploy_rc}")
                break
            time.sleep(0.5)

    except KeyboardInterrupt:
        print("\n[interrupt] stopping replay...")
    finally:
        if monitor is not None:
            monitor.stop()
        if master_fd is not None:
            try:
                send_key(master_fd, "O")
                time.sleep(0.2)
            except OSError:
                pass
        terminate_process_tree(deploy_proc)
        terminate_process_tree(sim_proc)
        if master_fd is not None:
            try:
                os.close(master_fd)
            except OSError:
                pass


if __name__ == "__main__":
    main()
