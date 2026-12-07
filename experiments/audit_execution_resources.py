"""Trusted-fixture resource enforcement audit.

No dataset source programs are executed.
"""

import hashlib
import json
import os
import selectors
import subprocess
import sys
import time

from pathlib import Path


OUTPUT = Path(sys.argv[1])
IMAGE = sys.argv[2]

MEMORY = 512 * 1024 * 1024
OUTPUT_LIMIT = 64 * 1024

FLAGS = [
    "--runtime=runc",
    "--network=none",
    "--read-only",
    "--user=65534:65534",
    "--cap-drop=ALL",
    "--security-opt=no-new-privileges:true",
    "--memory=512m",
    "--memory-swap=512m",
    "--cpus=1",
    "--pids-limit=64",
    "--ulimit=core=0:0",
    "--ulimit=nofile=256:256",
    "--tmpfs=/tmp:rw,exec,nosuid,nodev,size=64m,mode=1777",
    "--workdir=/tmp",
    "--env=HOME=/tmp",
    "--env=LANG=C.UTF-8",
    "--log-driver=none"
]


def docker(*args, timeout=30):

    return subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        check=True,
        timeout=timeout
    ).stdout.strip()


def run_fixture(name, script, seconds=10):

    cid = docker(
        "create",
        *FLAGS,
        "--entrypoint", "/bin/sh",
        IMAGE,
        "-ec", script
    )

    process = None
    selector = selectors.DefaultSelector()

    buffers = {
        "stdout": bytearray(),
        "stderr": bytearray()
    }

    reason = "completed"

    started = time.monotonic()

    try:

        process = subprocess.Popen(
            ["docker", "start", "-a", cid],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            stdin=subprocess.DEVNULL
        )

        for channel in buffers:

            pipe = getattr(process, channel)

            selector.register(
                pipe, selectors.EVENT_READ,
                channel
            )

        while selector.get_map():

            remaining = (
                seconds
                - (time.monotonic() - started)
            )

            if remaining <= 0:

                reason = "wall_timeout"
                break

            events = selector.select(
                timeout=min(remaining, 0.2)
            )

            for key, _ in events:

                data = os.read(
                    key.fileobj.fileno(),
                    8192
                )

                if not data:

                    selector.unregister(
                        key.fileobj
                    )

                    continue

                total = sum(
                    len(x)
                    for x in buffers.values()
                )

                available = OUTPUT_LIMIT - total

                buffers[key.data].extend(
                    data[:available]
                )

                if len(data) > available:

                    reason = "output_limit"
                    break

            if reason != "completed":
                break

        if reason != "completed":

            # Stop the container, not merely
            # the attached Docker client.

            subprocess.run(
                ["docker", "kill", cid],
                capture_output=True,
                timeout=10,
                check=False
            )

        try:

            process.wait(timeout=10)

        except subprocess.TimeoutExpired:

            process.kill()
            process.wait(timeout=5)

        state = json.loads(
            docker(
                "inspect",
                "--format", "{{json .State}}",
                cid
            )
        )

        assert state["Running"] is False

        result = {
            "fixture": name,
            "termination": reason,
            "exit_code": state["ExitCode"],
            "oom_killed": state["OOMKilled"],
            "elapsed_seconds":
                time.monotonic() - started,
            "stdout_bytes":
                len(buffers["stdout"]),
            "stderr_bytes":
                len(buffers["stderr"]),
            "stdout_sha256":
                hashlib.sha256(
                    buffers["stdout"]
                ).hexdigest(),
            "stderr_sha256":
                hashlib.sha256(
                    buffers["stderr"]
                ).hexdigest(),
            "stdout_preview":
                buffers["stdout"][:2000]
                .decode("utf-8", "replace"),
            "stderr_preview":
                buffers["stderr"][:2000]
                .decode("utf-8", "replace")
        }

        assert sum(
            len(x) for x in buffers.values()
        ) <= OUTPUT_LIMIT

        for channel, data in buffers.items():

            (
                OUTPUT / f"{name}.{channel}"
            ).write_bytes(data)

        print(
            f"{name:24s} "
            f"termination={reason:13s} "
            f"exit={result['exit_code']:3d} "
            f"OOM={result['oom_killed']}",
            flush=True
        )

        return result

    finally:

        selector.close()

        subprocess.run(
            ["docker", "rm", "-f", cid],
            capture_output=True,
            timeout=20,
            check=True
        )

        if process is not None:

            if process.poll() is None:

                process.kill()
                process.wait(timeout=5)

            process.stdout.close()
            process.stderr.close()


ISOLATION = r'''
python3 -I -B - <<'PY'
import os
import socket
from pathlib import Path

assert os.getuid() == 65534
assert os.getgid() == 65534

assert not Path("/data/workzone").exists()
assert not Path("/var/run/docker.sock").exists()

assert not list(Path("/dev").glob("nvidia*"))

assert os.statvfs("/").f_flag & os.ST_RDONLY

status = {}

for line in Path("/proc/self/status").read_text().splitlines():

    if ":" in line:

        key, value = line.split(":", 1)

        status[key] = value.strip()

assert int(status["CapEff"], 16) == 0
assert status["NoNewPrivs"] == "1"
assert status["Seccomp"] == "2"

interfaces = {
    name for _, name in socket.if_nameindex()
}

assert interfaces == {"lo"}, interfaces

cgroup = Path("/sys/fs/cgroup")

assert int(
    (cgroup / "memory.max").read_text()
) == 536870912

assert int(
    (cgroup / "memory.swap.max").read_text()
) == 0

assert int(
    (cgroup / "pids.max").read_text()
) == 64

quota, period = (
    cgroup / "cpu.max"
).read_text().split()

assert int(quota) == int(period)

temp = Path("/tmp")

capacity = os.statvfs(temp)

assert (
    capacity.f_blocks * capacity.f_frsize
    <= 64 * 1024 * 1024
)

probe = temp / "trusted_probe.txt"

probe.write_text("isolated")

assert probe.read_text() == "isolated"

print("[PASS] Runtime isolation")
print("[PASS] Cgroup CPU, memory and PID limits")
print("[PASS] Temporary storage limit")
print("[PASS] Non-root, seccomp and capabilities")
PY
'''


TOOLCHAINS = r'''
python3 --version
gcc --version
g++ --version
java -version 2>&1
javac -version
ruby --version
node --version

test "$(python3 -I -B -c 'print(42)')" = "42"
echo "[PASS] Python"

cat > test.c <<'C'
#include <stdio.h>
int main(void) {
    puts("42");
    return 0;
}
C

gcc -std=c11 -O2 test.c -o test_c
test "$(./test_c)" = "42"
echo "[PASS] C"

cat > test.cpp <<'CPP'
#include <iostream>
int main() {
    std::cout << 42 << "\n";
}
CPP

g++ -std=c++17 -O2 test.cpp -o test_cpp
test "$(./test_cpp)" = "42"
echo "[PASS] C++"

cat > Main.java <<'JAVA'
public class Main {
    public static void main(String[] args) {
        System.out.println(42);
    }
}
JAVA

javac -J-Xmx128m \
      -J-XX:ActiveProcessorCount=1 \
      Main.java

test "$(java \
    -Xmx128m \
    -XX:ActiveProcessorCount=1 \
    -cp . Main)" = "42"

echo "[PASS] Java"

test "$(ruby -e 'puts 42')" = "42"
echo "[PASS] Ruby"

test "$(node -e 'console.log(42)')" = "42"
echo "[PASS] JavaScript"
'''


PID_TEST = r'''
python3 -I -B - <<'PY'
import threading
from pathlib import Path

stop = threading.Event()
threads = []

try:

    for i in range(80):

        try:

            t = threading.Thread(
                target=stop.wait
            )

            t.start()
            threads.append(t)

        except RuntimeError:

            break

    assert 0 < len(threads) < 80

    events = {}

    for line in Path(
        "/sys/fs/cgroup/pids.events"
    ).read_text().splitlines():

        key, value = line.split()

        events[key] = int(value)

    assert events.get("max", 0) > 0

    print("Threads started:", len(threads))
    print("[PASS] Process limit enforced")

finally:

    stop.set()

    for t in threads:

        t.join(timeout=2)
PY
'''


def main():

    results = []

    tests = [
        ("isolation", ISOLATION, 15),
        ("six_language_runtime", TOOLCHAINS, 45),
        ("pid_limit", PID_TEST, 15),
        ("wall_timeout", "sleep 20", 5),
        (
            "output_limit",
            "python3 -I -B -c "
            "'print(\"x\" * 100000)'",
            10
        ),
        (
            "memory_limit",
            "exec python3 -I -B -c "
            "'x = bytearray(700 * 1024 * 1024)'",
            15
        )
    ]

    for name, script, seconds in tests:

        result = run_fixture(
            name, script, seconds
        )

        results.append(result)

        # Preserve every result immediately.

        (OUTPUT / "fixture_results.json").write_text(
            json.dumps(results, indent=2) + "\n"
        )

        print(result["stdout_preview"][:1500])

    indexed = {
        r["fixture"]: r for r in results
    }

    for name in (
        "isolation",
        "six_language_runtime",
        "pid_limit"
    ):

        r = indexed[name]

        assert r["termination"] == "completed", r

        assert r["exit_code"] == 0, r

        assert not r["oom_killed"], r

    assert indexed["wall_timeout"][
        "termination"
    ] == "wall_timeout"

    assert indexed["output_limit"][
        "termination"
    ] == "output_limit"

    assert indexed["memory_limit"][
        "oom_killed"
    ] is True

    assert indexed["memory_limit"][
        "exit_code"
    ] == 137

    # Record the actual installed package versions.

    packages = docker(
        "run", "--rm",
        *FLAGS,
        "--entrypoint", "/usr/bin/dpkg-query",
        IMAGE,
        "-W",
        timeout=30
    )

    (OUTPUT / "installed_packages.txt").write_text(
        packages + "\n"
    )

    summary = {
        "image_id": IMAGE,
        "container_flags": FLAGS,
        "trusted_fixtures": len(results),
        "all_selected_fixtures_passed": True,
        "resource_limits_verified": True,
        "dataset_programs_executed": 0,
        "test_evaluated": False,
        "complete_security_certification": False,
        "results": results
    }

    (OUTPUT / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )

    print("[PASS] All six trusted fixture groups")
    print("[PASS] All six language toolchains")
    print("[PASS] Wall-clock termination")
    print("[PASS] Output capture limit")
    print("[PASS] Memory enforcement")
    print("[PASS] Process enforcement")
    print("[PASS] Runtime package inventory saved")
    print("[PASS] No dataset programs executed")


if __name__ == "__main__":

    main()
