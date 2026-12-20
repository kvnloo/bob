#!/usr/bin/env python3
"""Check the optional Apple Silicon build. Run from the repository root."""
import argparse
import json
import math
import re
import runpy
import subprocess
import tempfile
import time
from pathlib import Path
from statistics import median

png_read = runpy.run_path("tools/mcp/bob-mcp.py")["png_read"]
SPHERES = Path("examples/material_spheres.pipe")
ISSUE_34 = """
bevelled = box(4,2,0.4) | bevel(vertical,0.3,segs=6)
cutout = box(4,2,0.4) | cut(cyl(0.5,0.6,segs=64))
plate = box(4,2,0.4) | bevel(vertical,0.3,segs=6) | cut(cyl(0.5,0.6,segs=64))
  | cut(cyl(0.25,0.6,segs=48), at=[(1.4,0.5,0),(-1.4,0.5,0),(1.4,-0.5,0),(-1.4,-0.5,0)])
"""
# The sun reaches the left half after 64 transparent intersections. The roof blocks the right.
LAYERS = """
base = box(10,10,0.1) | mat("plastic")
layers = [box(4,4,0.01,at=(0,0,2+i*0.03)) for i in range(32)] | mat(alpha=0)
roof = box(2,4,0.1,at=(1,0,5))
world(color=(0,0,0))
sun((0,0,-1), strength=3)
camera((0,-3,1), (0,0,0.05), fov=20)
render(ground=false, denoise=false, bounces=1, bloom=0)
"""


def check(ok, message):
    if not ok:
        raise SystemExit(f"FAIL: {message}")


def rgb(path, size):
    w, h, channels, _, rows = png_read(path.read_bytes())
    pixels = b"".join(rows)
    check(f"{w}x{h}" == size and channels == 3 and len(pixels) == w*h*3, f"invalid image {path}")
    return pixels


def metrics(a, b):
    # Display-referred, 8-bit RGB. PSNR uses the mean squared error over all channels.
    absolute = squared = 0
    for x, y in zip(a, b):
        d = x - y
        absolute += abs(d)
        squared += d*d
    db = 10 * math.log10(255**2 * len(a) / squared) if squared else math.inf
    return absolute / len(a), db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("target/bob-metal"))
    parser.add_argument("--all", action="store_true", help="check benchmark parts and all available examples")
    parser.add_argument("--benchmark", action="store_true", help="also time four scenes at 1080p, 64 spp")
    args = parser.parse_args()
    binary = args.bin.resolve()
    if not binary.is_file():
        parser.error(f"build {binary} first or pass --bin PATH")

    def invoke(verb, *options, script=""):
        cmd = [binary, verb, "--full", *options]
        start = time.perf_counter()
        proc = subprocess.run(cmd, input=script, capture_output=True, text=True,
                              timeout=600 if verb == "render" else 30)
        wall = time.perf_counter() - start
        check(proc.returncode == 0, proc.stderr or proc.stdout or f"{cmd} exited {proc.returncode}")
        return json.loads(proc.stdout), wall

    def render(scene, mode, size, spp, frames=1, use_default=False):
        output = tmp / f"{mode}.png"
        output.unlink(missing_ok=True)
        options = [] if use_default else [f"--{mode}"]
        stats, wall = invoke("render", *options, "--out", output, "--size", size,
                             "--spp", str(spp), "--frames", str(frames), scene)
        backend = "metal" if mode == "gpu" else "cpu"
        fields = stats["render"].split()
        check(f"backend={backend}" in fields and f"spp={spp}" in fields, stats["render"])
        check(frames > 1 or output.is_file(), f"{scene}: no {mode} image")
        return wall

    def compare(scene, size, spp, repeat=False, benchmark=False):
        times = {"cpu": [], "gpu": []}
        # Only in benchmark mode, discard the first pair and alternate the timed order.
        for i in range(4 if benchmark else 1):
            for mode in (("gpu", "cpu") if i % 2 == 0 else ("cpu", "gpu")):
                elapsed = render(scene, mode, size, spp)
                if i:
                    times[mode].append(elapsed)
        gpu = rgb(tmp / "gpu.png", size)
        if repeat:  # Denoising must not depend on uninitialised guide buffers.
            render(scene, "gpu", size, spp, use_default=True)
            check(gpu == rgb(tmp / "gpu.png", size), f"{scene}: Metal repeat differs")
        mae, db = metrics(rgb(tmp / "cpu.png", size), gpu)
        line = f"{scene.stem:24} MAE {mae:.4g}  PSNR {db:.2f} dB"
        if benchmark:
            cpu, metal = median(times["cpu"]), median(times["gpu"])
            line += f"  CPU {cpu:.3f}s  Metal {metal:.3f}s  CPU/Metal {cpu/metal:.2f}x"
        print(line, flush=True)
        # Allow isolated ray-hit differences from FP32 while bounding broad and localized errors.
        check(mae < 2 and db > 33, f"{scene}: CPU/Metal image mismatch")

    with tempfile.TemporaryDirectory(prefix="bob-metal-") as directory:
        tmp = Path(directory)
        parts = invoke("eval", "-", script=ISSUE_34)[0]["parts"]
        for name, genus in [("bevelled", 0), ("cutout", 1), ("plate", 5)]:
            p = parts[name]
            check(p["watertight"] and p["components"] == 1 and p["genus"] == genus, f"#34 {name}: {p}")
        compare(SPHERES, "480x270", 16, repeat=True)
        layers = tmp / "layers.pipe"
        layers.write_text(LAYERS)
        render(layers, "gpu", "64x64", 4)
        row = rgb(tmp / "gpu.png", "64x64")[32*64*3:33*64*3]
        check(min(row[12*3:20*3]) > 120 and max(row[44*3:52*3]) < 10, "shadow after 64 crossings")
        # Transparent backgrounds (unlike transparent shadows) need CPU coverage.
        scene = """item = box(1)
camera((0,-3,1),(0,0,0),fov=40)
render(transparent=true, size=(65,47), spp=4)
"""
        for mode in ("cpu", "gpu"):
            path = tmp / f"alpha-{mode}.png"
            result, _ = invoke("render", f"--{mode}", "--out", path, "-", script=scene)
            check("backend=cpu" in result["render"].split(), result["render"])
        data = (tmp / "alpha-gpu.png").read_bytes()
        check(data == (tmp / "alpha-cpu.png").read_bytes(), "transparent fallback differs from CPU")
        _, _, channels, _, rows = png_read(data)
        check(channels == 4 and {0, 255} <= set(b"".join(rows)[3::4]), "missing alpha coverage")
        render("examples/animation.pipe", "gpu", "137x83", 4, frames=3)
        frames = sorted(tmp.glob("gpu*.png"))
        check(frames == [tmp / f"gpu_{i:04d}.png" for i in range(3)], "wrong frame names")
        check(len({rgb(f, "137x83") for f in frames}) == 3, "animation did not move")
        print("PASS #34 topology, Metal repeat, transparent shadows, animation")

        if args.all:
            # Frames 0 and 1 change only material and camera, frame 2 moves vertices and
            # frame 3 reuses the new geometry.
            sequence = tmp / "sequence.png"
            single = tmp / "single.png"
            script = """
item = box(0.7, at=(0.4*(k//2),0,0)) | mat(color=(0.2*k,0.4,0.7))
camera((0.1*k,-3,1),(0,0,0),fov=40)
render(size=(96,64), spp=4, frames=4, fps=12)
"""
            result, _ = invoke("eval", "--gpu", "--render", sequence, "-",
                               script="k = frame + frames - 4 + fps - 12\n" + script)
            paths = [tmp / f"sequence_{k:04d}.png" for k in range(4)]
            check(result["written"] == list(map(str, paths)), "out-of-order frame list")
            check("as=0.000ms" in result["render"].split(), "unchanged geometry rebuilt")
            for k, path in enumerate(paths):
                invoke("render", "--gpu", "--frames", "1", "--out", single, "-",
                       script=f"k = {k}\n" + script)
                check(path.read_bytes() == single.read_bytes(), f"frame {k} differs from independent render")
            check(len({path.read_bytes() for path in paths}) == 4, "stale frame data")
            # A failing stage must stop the others, and the earliest failing frame is reported.
            for path, source, error, count in [
                ("bad.png", "k = missing() if frame == 2 else frame\n" + script, "frame 2:", 2),
                ("missing/out.png", "k = missing() if frame == 1 else frame\n" + script, "writing", 0),
                ("limit.png", "render(bloom=1, frames=4, size=(8,16385))\n", "Metal bloom", 0),
            ]:
                failed = subprocess.run([binary, "render", "--gpu", "--out", tmp / path, "-"],
                                        input=source, text=True, capture_output=True, timeout=30)
                check(failed.returncode == 1 and error in failed.stderr, f"{path}: {failed.stderr}")
                prefix = (tmp / path).with_suffix("")
                check(sorted(prefix.parent.glob(prefix.name + "_*.png")) ==
                      [Path(f"{prefix}_{k:04d}.png") for k in range(count)], f"{path}: wrong output frames")
            print("PASS ordered frames, geometry reuse, moving vertices and pipeline errors")
            # Very tall images can pass the area check despite an unbounded blur radius.
            bad = tmp / "invalid.png"
            proc = subprocess.run([binary, "render", "--size", "8x16385", "--out", bad, "-"],
                                  input="render(bloom=0.1)\n", text=True, capture_output=True, timeout=30)
            check(proc.returncode == 1 and "Metal bloom" in proc.stderr and not bad.exists(),
                  "oversized bloom should report an error")
            # No triangles, multiple accumulation batches, and a partial final tile.
            sky = tmp / "sky.pipe"
            sky.write_text('world(color=(0.2,0.3,0.6))\nrender(ground=false)\n')
            compare(sky, "93x55", 257)
            compare(Path("examples/camera_lens.pipe"), "4121x31", 4)
            report = json.loads(Path("bench/results/blender.json").read_text())
            tasks = report["tasks"]
            for t in tasks:
                name, ref = t["task"], t["bob_self"]
                if name == "subdiv_blob" and report["machine"]["bob_version"] == "bob 0.1.7":
                    # 7b02f83 splits non-planar quads along the shorter diagonal. Use the volume
                    # measured with Linux 0.1.10.
                    ref = {**ref, "volume": 0.5683540789406215}
                if name == "subdiv_mug" and report["machine"]["bob_version"] == "bob 0.1.7":
                    # f65f48f moved the handle into the cup. The old fixture had two shells.
                    ref = {**ref, "components": 1, "genus": 1, "volume": 0.689454557837695}
                parts = invoke("eval", f"bench/tasks/{name}.pipe")[0]["parts"]
                p = parts[t["part"]]
                for field in ("watertight", "components", "genus"):
                    check(p[field] == ref[field], f"{name}: {field} {p[field]} vs {ref[field]}")
                check(math.isclose(p["volume"], ref["volume"], rel_tol=1e-6, abs_tol=1e-12),
                      f"{name}: volume {p['volume']} vs {ref['volume']}")
            print(f"PASS {len(tasks)} parts against Bob's recorded self-reports")
            examples = sorted(Path("examples").glob("*.pipe"))
            skipped = 0
            for scene in examples:
                assets = re.findall(r'"([^"]+\.hdr)"', scene.read_text())
                missing = [path for path in assets if not Path(path).is_file()]
                if missing:
                    skipped += 1
                    print(f"SKIP {scene.name} (missing {', '.join(missing)})")
                else:
                    compare(scene, "257x157", 12)
            print(f"PASS {len(examples)-skipped} examples at 257x157, 12 spp ({skipped} skipped)")

        if args.benchmark:
            print("Median wall time for three fresh processes per backend")
            print("after one warmup each, including startup and PNG write. Metrics use the last pair.")
            print("320x180, 4 spp")
            compare(SPHERES, "320x180", 4, benchmark=True)
            print("1920x1080, 64 spp")
            for name in ("material_spheres", "studio_product", "physical_sky_sunset", "interior_table"):
                compare(Path(f"examples/{name}.pipe"), "1920x1080", 64, benchmark=True)


if __name__ == "__main__":
    main()
