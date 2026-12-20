"""Offline measurements. Never export file paths, raw command lines or environment."""

from collections import Counter
from hashlib import sha256
import json
import os
from pathlib import Path
import sys
import time

CGROUP = Path("/sys/fs/cgroup")
TOOLS = {
    "ccache", "clang", "clang++", "cc1", "cc1plus", "cmake", "ninja",
    "wasm-ld", "wasm-opt", "wasm-emscripten", "llvm-ar", "ld", "node",
    "python3", "git", "ctest", "chromium", "chrome",
}


def number(name):
    try:
        return int((CGROUP / name).read_text())
    except (OSError, ValueError):
        return None


def counter(file, name):
    try:
        for row in (CGROUP / file).read_text().splitlines():
            key, value = row.split()
            if key == name:
                return int(value)
    except (OSError, ValueError):
        pass
    return None


def counts():
    result = Counter()
    for path in Path("/proc").glob("[0-9]*/comm"):
        if path.parent.name == str(os.getpid()):
            continue
        try:
            name = path.read_text(errors="replace").strip()
        except OSError:
            continue
        if name in TOOLS:
            result[name] += 1
    return result


def sample():
    disk = os.statvfs(".")
    return {
        "unix_ms": time.time_ns() // 1_000_000,
        "monotonic_ns": time.monotonic_ns(),
        "cpu_us": counter("cpu.stat", "usage_usec"),
        "throttled_us": counter("cpu.stat", "throttled_usec"),
        "oom_kills": counter("memory.events", "oom_kill"),
        "memory_bytes": number("memory.current"),
        "peak_bytes": number("memory.peak"),
        "free_bytes": disk.f_bavail * disk.f_frsize,
        "processes": counts(),
    }


def identity(root, path):
    try:
        file = path.resolve()
        if not file.is_relative_to(root) or not file.is_file():
            return None
        total = 0
        checksum = sha256()
        with file.open("rb") as stream:
            while chunk := stream.read(256 * 1024):
                total += len(chunk)
                checksum.update(chunk)
        return {"sha256": checksum.hexdigest(), "bytes": total}
    except OSError:
        return None


def dependencies(build, digest):
    """Stream ninja -t deps once. Unknown or incomplete inputs cannot establish a match."""
    cache = {}
    result = {}
    sdk = Path.cwd() / ".tools"
    current = None
    for line in sys.stdin:
        line = line.rstrip("\n")
        if not line.startswith("    "):
            current = None
            output, _, details = line.partition(": #deps ")
            count = details.partition(",")[0]
            if count.isdecimal() and details.endswith("(VALID)"):
                current = {"count": int(count), "observed": 0, "parts": []}
                result[output] = current
            continue
        if current is None:
            continue
        name = line[4:]
        if name not in cache:
            path = Path(os.path.abspath(build / name))
            root = sdk if path.is_relative_to(sdk) else build.parents[3]
            data = identity(root, path)
            cache[name] = digest(str(path)) + data["sha256"] if data else None
        if cache[name]:
            current["observed"] += 1
            current["parts"].append(cache[name])
    for record in result.values():
        parts = record.pop("parts")
        if parts and len(parts) == record["count"]:
            record["sha256"] = sha256("".join(sorted(parts)).encode()).hexdigest()
    return result


def compile_timings(build):
    """Compare observed inputs and outputs, never decide cache validity."""
    times = {}
    links = set()
    for line in (build / ".ninja_log").read_text().splitlines():
        fields = line.split("\t")
        if len(fields) == 5 and fields[3].endswith((".o", ".obj")):
            times[fields[3]] = [int(fields[0]), int(fields[1])]
        elif len(fields) == 5 and fields[3].endswith((".a", ".wasm", ".mjs")):
            kind = "archive" if fields[3].endswith(".a") else "runtime"
            links.add((kind, int(fields[0]), int(fields[1])))

    def digest(value):
        # Remove the two output roots that differ solely by build selection.
        # Preserve flags, defines, compiler and the source's relative path.
        for directory in ("build", "source-inputs"):
            prefix = build.parents[3] / directory / "wasm" / build.parent.name / build.name
            value = value.replace(str(prefix) + "/", f"<{directory}>/")
        return sha256(value.encode()).hexdigest()

    inputs = dependencies(build, digest)
    objects = []
    for entry in json.loads((build / "compile_commands.json").read_text()):
        output = entry.get("output")
        if output in times:
            directory = Path(entry.get("directory", build))
            objects.append({
                "source_path": digest(entry["file"]),
                "source": identity(build.parents[3], directory / entry["file"]),
                "object": identity(build, build / output),
                "command": digest(entry["command"]),
                "dependencies": inputs.get(output),
                "interval_ms": times[output],
            })
    return {"ninja_objects": len(times), "matched_objects": objects, "link_intervals_ms": sorted(links)}


def sdk_libraries(cache):
    directory = cache / "sysroot/lib"
    archives = {}
    for file in sorted(directory.rglob("*")):
        if file.suffix in {".a", ".bc"} and not file.is_symlink():
            key = sha256(file.relative_to(directory).as_posix().encode()).hexdigest()
            archives[key] = identity(cache, file)
    return {"archives": archives, "lib_directory": directory.is_dir()}


if __name__ == "__main__":
    root = Path(os.environ["RUNNER_TEMP"]) / "bic-pipeline-metrics"
    root.mkdir(exist_ok=True)
    if sys.argv[1] == "objects":
        build = Path(sys.argv[2]).resolve()
        start = time.monotonic_ns()
        report = compile_timings(build)
        report["probe_ms"] = (time.monotonic_ns() - start) / 1_000_000
        (root / f"objects-{build.name}.json").write_text(json.dumps(report))
    elif sys.argv[1] in {"sdk-before", "sdk-after"}:
        start = time.monotonic_ns()
        report = sdk_libraries(Path(os.environ["EM_CACHE"]).resolve())
        report["probe_ms"] = (time.monotonic_ns() - start) / 1_000_000
        (root / f"{sys.argv[1]}-{sys.argv[2]}.json").write_text(json.dumps(report))
    else:
        with (root / f"resources-{sys.argv[1]}.jsonl").open("x") as stream:
            while os.getppid() == int(sys.argv[2]):
                print(json.dumps(sample()), file=stream, flush=True)
                time.sleep(1)
