#!/usr/bin/env python3
"""
Submit an autoresearch training job to RunPod.

Creates an H100 SXM pod, waits for SSH, rsyncs local code, then runs training.
A watchdog timer on the pod ensures it self-terminates even if the client disconnects.

Usage:
    python scripts/runpod_submit.py                     # submit job
    python scripts/runpod_submit.py --attach POD_ID     # reattach to logs
    python scripts/runpod_submit.py --terminate POD_ID  # manual cleanup
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time
import urllib.request
import urllib.error

# ---------------------------------------------------------------------------
# Load .env file (no external dependencies)
# ---------------------------------------------------------------------------

def load_dotenv():
    """Load key=value pairs from .env file in project root."""
    env_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), ".env")
    if not os.path.exists(env_path):
        return
    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            key, value = key.strip(), value.strip()
            if not os.environ.get(key):
                os.environ[key] = value

load_dotenv()

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

RUNPOD_API_URL = "https://api.runpod.io/graphql"
GPU_TYPE_ID = "NVIDIA H100 80GB HBM3"
IMAGE_NAME = "runpod/autoresearch:1.0.3-cuda1281-ubuntu2204"
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
POLL_INTERVAL = 10
SSH_OPTS = ["-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR"]
RSYNC_EXCLUDES = [".venv", "__pycache__", ".git", "worktrees", "results", "dev", ".pytest_cache"]


# ---------------------------------------------------------------------------
# RunPod GraphQL client
# ---------------------------------------------------------------------------

def graphql(api_key, query):
    """Execute a RunPod GraphQL query/mutation."""
    data = json.dumps({"query": query}).encode()
    req = urllib.request.Request(
        f"{RUNPOD_API_URL}?api_key={api_key}",
        data=data,
        headers={
            "Content-Type": "application/json",
            "User-Agent": "autoresearch/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            result = json.loads(resp.read())
    except urllib.error.HTTPError as e:
        body = e.read().decode() if e.fp else ""
        print(f"HTTP {e.code}: {body}", file=sys.stderr)
        sys.exit(1)

    if "errors" in result:
        for err in result["errors"]:
            print(f"API error: {err.get('message', err)}", file=sys.stderr)
        sys.exit(1)

    return result.get("data", {})


# ---------------------------------------------------------------------------
# Pod script (sent via scp, runs detached on pod)
# ---------------------------------------------------------------------------

POD_SCRIPT = r"""#!/bin/bash
set -euo pipefail

export RUNPOD_API_KEY="__RUNPOD_API_KEY__"
export WANDB_API_KEY="__WANDB_API_KEY__"
POD_ID="__POD_ID__"
TIMEOUT=__TIMEOUT__

echo "================================================"
echo "  autoresearch training job"
echo "  Pod:     $POD_ID"
echo "  Timeout: ${TIMEOUT}s"
echo "================================================"

# ---------------------------------------------------
# Self-destruct: terminates pod via RunPod API
# Works even if the submitting client disconnects
# ---------------------------------------------------
terminate_pod() {
    echo ""
    echo ">>> Terminating pod $POD_ID..."
    PAYLOAD="{\"query\": \"mutation { podTerminate(input: {podId: \\\"${POD_ID}\\\"}) }\"}"
    curl -sf -X POST "__RUNPOD_API_URL__?api_key=$RUNPOD_API_KEY" \
        -H "Content-Type: application/json" \
        -d "$PAYLOAD" \
        || echo "Warning: terminate API call failed"
}

# Watchdog timer - runs in background, fires after TIMEOUT seconds
(
    sleep "$TIMEOUT"
    echo ""
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    echo "  WATCHDOG: Timeout reached. Terminating pod."
    echo "!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!"
    terminate_pod
) &
WATCHDOG_PID=$!
echo "Watchdog started (PID $WATCHDOG_PID)"
echo ""

# ---------------------------------------------------
# Setup
# ---------------------------------------------------
echo "=== Step 1/4: Setup environment ==="
if ! command -v uv &>/dev/null; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
export PATH="$HOME/.local/bin:$PATH"

cd /workspace/autoresearch
uv sync --extra logging

# ---------------------------------------------------
# Training job
# ---------------------------------------------------
echo ""
echo "=== Step 2/4: Download data (__NUM_SHARDS__ training shard + eval shard) ==="
uv run prepare.py --num-shards __NUM_SHARDS__

SEED=__SEED__
if [ "$SEED" -ne 42 ]; then
    echo "Patching random seed to $SEED"
    sed -i "s/torch.manual_seed(42)/torch.manual_seed($SEED)/" experiment/cuda/training_loop.py
    sed -i "s/torch.cuda.manual_seed(42)/torch.cuda.manual_seed($SEED)/" experiment/cuda/training_loop.py
fi

echo ""
echo "=== Step 3/4: Train (seed=$SEED) ==="
uv run train.py 2>&1 | tee /workspace/train.log

echo ""
echo "=== Step 4/4: Results ==="
grep -A 20 "^---" /workspace/train.log || true

# ---------------------------------------------------
# Cleanup: kill watchdog, wait for log retrieval, then terminate
# ---------------------------------------------------
kill $WATCHDOG_PID 2>/dev/null || true
echo ""
echo "=== Job complete. Pod will stay alive for 5 minutes for log retrieval. ==="
echo "=== Use --terminate $POD_ID to clean up early. ==="
sleep 300
echo "=== Grace period expired. Terminating pod. ==="
terminate_pod
"""


def build_pod_script(api_key, pod_id, timeout_secs, num_shards, wandb_api_key="", seed=42):
    """Build the pod script with configuration baked in."""
    return (
        POD_SCRIPT
        .replace("__RUNPOD_API_URL__", RUNPOD_API_URL)
        .replace("__RUNPOD_API_KEY__", api_key)
        .replace("__WANDB_API_KEY__", wandb_api_key)
        .replace("__POD_ID__", pod_id)
        .replace("__TIMEOUT__", str(timeout_secs))
        .replace("__NUM_SHARDS__", str(num_shards))
        .replace("__SEED__", str(seed))
    )


# ---------------------------------------------------------------------------
# Pod lifecycle
# ---------------------------------------------------------------------------

def ssh_cmd(ip, port):
    """Build base SSH command list."""
    return ["ssh", *SSH_OPTS, "-p", str(port), f"root@{ip}"]


def create_pod(api_key, name, cloud_type="ALL", spot=False):
    """Create a pod on RunPod. Use spot=True for interruptible (cheaper) instances."""
    mutation = "podRentInterruptable" if spot else "podFindAndDeployOnDemand"
    query = f"""
    mutation {{
      {mutation}(input: {{
        name: "{name}"
        imageName: "{IMAGE_NAME}"
        gpuTypeId: "{GPU_TYPE_ID}"
        gpuCount: 1
        cloudType: {cloud_type}
        containerDiskInGb: 50
        volumeInGb: 20
        volumeMountPath: "/workspace"
        ports: "22/tcp,8888/http"
        startSsh: true
      }}) {{
        id
        name
        desiredStatus
        imageName
        costPerHr
      }}
    }}
    """
    data = graphql(api_key, query)
    result_key = "podRentInterruptable" if spot else "podFindAndDeployOnDemand"
    pod = data.get(result_key)
    if not pod:
        print(f"Failed to create pod. Response: {json.dumps(data, indent=2)}", file=sys.stderr)
        sys.exit(1)
    return pod


def get_pod(api_key, pod_id):
    """Get current pod status."""
    query = f"""
    query {{
      pod(input: {{podId: "{pod_id}"}}) {{
        id
        name
        desiredStatus
        runtime {{
          uptimeInSeconds
          ports {{ ip isIpPublic privatePort publicPort type }}
          gpus {{ id gpuUtilPercent memoryUtilPercent }}
        }}
      }}
    }}
    """
    data = graphql(api_key, query)
    return data.get("pod")


def terminate_pod_api(api_key, pod_id):
    """Terminate a pod via API."""
    query = f"""
    mutation {{
      podTerminate(input: {{podId: "{pod_id}"}})
    }}
    """
    return graphql(api_key, query)


def wait_for_ssh(api_key, pod_id, max_wait=300):
    """Poll until SSH is accepting connections. Returns (ip, port)."""
    print("Waiting for SSH...")
    start = time.time()
    while time.time() - start < max_wait:
        try:
            info = get_pod(api_key, pod_id)
        except Exception:
            time.sleep(POLL_INTERVAL)
            continue

        if info is None:
            print("Pod disappeared.", file=sys.stderr)
            sys.exit(1)

        status = info.get("desiredStatus", "")
        if status in ("TERMINATED", "EXITED"):
            print(f"Pod {status} before becoming ready.", file=sys.stderr)
            sys.exit(1)

        runtime = info.get("runtime") or {}
        for p in (runtime.get("ports") or []):
            if p.get("privatePort") == 22 and p.get("isIpPublic"):
                ip, port = p["ip"], p["publicPort"]
                try:
                    r = subprocess.run(
                        [*ssh_cmd(ip, port), "echo ok"],
                        capture_output=True, timeout=10,
                    )
                    if r.returncode == 0:
                        return ip, port
                except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                    pass

        elapsed = int(time.time() - start)
        print(f"\r  [{elapsed}s] status={status}, waiting...    ", end="", flush=True)
        time.sleep(POLL_INTERVAL)

    print(f"\nTimed out waiting for SSH after {max_wait}s.", file=sys.stderr)
    sys.exit(1)


def rsync_code(ip, port, source_dir=None):
    """Rsync local project code to the pod."""
    src = source_dir or PROJECT_ROOT
    print(f"Syncing code to pod from {src}...")
    exclude_args = []
    for exc in RSYNC_EXCLUDES:
        exclude_args.extend(["--exclude", exc])

    result = subprocess.run(
        ["rsync", "-az", "--no-owner", "--no-group", *exclude_args,
         "-e", f"ssh {' '.join(SSH_OPTS)} -p {port}",
         f"{src}/", f"root@{ip}:/workspace/autoresearch/"],
        capture_output=True, text=True, timeout=120,
    )
    if result.returncode not in (0, 23):  # 23 = partial transfer (chown warnings)
        print(f"rsync failed: {result.stderr}", file=sys.stderr)
        sys.exit(1)
    print("Code synced.")


def launch_job(ip, port, script):
    """SCP the job script to the pod and run it detached."""
    # Write script to temp file, scp to pod
    tmp = "/tmp/autoresearch_job.sh"
    with open(tmp, "w") as f:
        f.write(script)

    subprocess.run(
        ["scp", *SSH_OPTS, "-P", str(port), tmp, f"root@{ip}:/workspace/run_job.sh"],
        capture_output=True, timeout=15, check=True,
    )

    # Launch fully detached (close all fds so SSH doesn't hang)
    result = subprocess.run(
        [*ssh_cmd(ip, port),
         "chmod +x /workspace/run_job.sh && "
         "nohup bash /workspace/run_job.sh > /workspace/job.log 2>&1 < /dev/null & "
         "echo $!"],
        capture_output=True, text=True, timeout=30,
    )
    if result.returncode != 0:
        print(f"Failed to launch: {result.stderr}", file=sys.stderr)
        sys.exit(1)

    pid = result.stdout.strip().split("\n")[-1]
    print(f"Job launched (PID {pid})")
    return pid


def tail_logs(ip, port, api_key, pod_id):
    """Tail the job log over SSH."""
    print("\nStreaming job output (Ctrl+C to detach -- watchdog still protects you):\n")
    print("=" * 60)

    try:
        proc = subprocess.Popen(
            [*ssh_cmd(ip, port), "tail -f /workspace/job.log"],
            stdout=sys.stdout, stderr=sys.stderr,
        )
        proc.wait()
    except KeyboardInterrupt:
        proc.terminate()
        print(f"\n\nDetached. Pod still running -- watchdog will handle cleanup.")
        print(f"  Reattach:   python scripts/runpod_submit.py --attach {pod_id}")
        print(f"  Terminate:  python scripts/runpod_submit.py --terminate {pod_id}")


def monitor_pod(api_key, pod_id):
    """Poll pod status until terminated."""
    print("\nMonitoring pod status...")
    start = time.time()

    while True:
        elapsed = time.time() - start
        try:
            info = get_pod(api_key, pod_id)
        except Exception:
            time.sleep(POLL_INTERVAL)
            continue

        if info is None:
            print(f"\n[{elapsed:.0f}s] Pod terminated. Done.")
            return

        status = info.get("desiredStatus", "unknown")
        if status in ("TERMINATED", "EXITED"):
            print(f"\n[{elapsed:.0f}s] Pod {status}. Done.")
            return

        runtime = info.get("runtime") or {}
        gpus = runtime.get("gpus") or []
        gpu_str = ""
        if gpus:
            g = gpus[0]
            gpu_str = f" | GPU {g.get('gpuUtilPercent', '?')}%"

        print(f"\r  [{elapsed:.0f}s] {status}{gpu_str}      ", end="", flush=True)
        time.sleep(POLL_INTERVAL)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Submit autoresearch training job to RunPod",
    )
    parser.add_argument(
        "--timeout", type=int, default=1200,
        help="Pod self-destruct timeout in seconds (default: 1200)",
    )
    parser.add_argument(
        "--num-shards", type=int, default=1,
        help="Training shards to download (default: 1)",
    )
    parser.add_argument(
        "--name", default="autoresearch-test",
        help="Pod name (default: autoresearch-test)",
    )
    parser.add_argument(
        "--secure", action="store_true",
        help="Use secure cloud instead of any available",
    )
    parser.add_argument(
        "--on-demand", action="store_true",
        help="Use on-demand pricing instead of spot (default is spot/interruptible)",
    )
    parser.add_argument(
        "--terminate", metavar="POD_ID",
        help="Terminate a pod by ID",
    )
    parser.add_argument(
        "--attach", metavar="POD_ID",
        help="Attach to a running pod and stream logs",
    )
    parser.add_argument(
        "--source-dir",
        help="Directory to rsync to the pod (default: project root)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Random seed for training (default: 42)",
    )
    args = parser.parse_args()

    api_key = os.environ.get("RUNPOD_API_KEY")
    if not api_key:
        print("Error: Set RUNPOD_API_KEY environment variable", file=sys.stderr)
        print("  export RUNPOD_API_KEY='rpa_...'", file=sys.stderr)
        sys.exit(1)

    # Handle --terminate
    if args.terminate:
        print(f"Terminating pod {args.terminate}...")
        terminate_pod_api(api_key, args.terminate)
        print("Done.")
        return

    # Handle --attach
    if args.attach:
        ip, port = wait_for_ssh(api_key, args.attach)
        print(f"\nSSH: root@{ip}:{port}")
        tail_logs(ip, port, api_key, args.attach)
        monitor_pod(api_key, args.attach)
        return

    # Create pod
    cloud = "SECURE" if args.secure else "ALL"
    spot = not args.on_demand
    pricing = "on-demand" if args.on_demand else "spot"
    print(f"Creating pod: {args.name}")
    print(f"  GPU:     {GPU_TYPE_ID}")
    print(f"  Image:   {IMAGE_NAME}")
    print(f"  Cloud:   {cloud}")
    print(f"  Pricing: {pricing}")
    print(f"  Timeout: {args.timeout}s (pod self-destructs)")
    print(f"  Shards:  {args.num_shards}")
    print()

    pod = create_pod(api_key, args.name, cloud_type=cloud, spot=spot)
    pod_id = pod["id"]
    cost = pod.get("costPerHr", "?")
    print(f"Pod created: {pod_id} (${cost}/hr)")
    print(f"Dashboard:   https://www.runpod.io/console/pods/{pod_id}")
    print()

    # Wait for SSH
    ip, port = wait_for_ssh(api_key, pod_id)
    print(f"\nSSH ready: root@{ip}:{port}")

    # Rsync local code to pod
    source_dir = os.path.abspath(args.source_dir) if args.source_dir else None
    rsync_code(ip, port, source_dir=source_dir)

    # Build and launch the job script
    wandb_key = os.environ.get("WANDB_API_KEY", "")
    script = build_pod_script(api_key, pod_id, args.timeout, args.num_shards, wandb_api_key=wandb_key, seed=args.seed)
    launch_job(ip, port, script)

    # Stream logs
    tail_logs(ip, port, api_key, pod_id)

    # If tail_logs returns (pod terminated or SSH dropped), monitor until done
    monitor_pod(api_key, pod_id)


if __name__ == "__main__":
    main()
