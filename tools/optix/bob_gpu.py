"""Render Bob stills and animations on a CUDA device with OptiX."""

import argparse
import ctypes as C
import json
import re
import sys
import time
from functools import partial
from pathlib import Path

from gpu_runtime import load_gpu
from modeling import export_model, scene_for_render

TIMINGS = ("init_ms", "build_ms", "trace_ms", "denoise_ms", "copy_ms")


class Stats(C.Structure):
    """Keep in sync with scene.h."""

    _fields_ = [
        ("device", C.c_char * 128),
        ("error", C.c_char * 2048),
        *((key, C.c_float) for key in TIMINGS),
        *((key, C.c_int) for key in ("major", "minor", "ordinal")),
    ]


def load_renderer():
    lib, ptx = load_gpu("pathtrace.ptx")
    func = lib.bob_optix_render_frame_v1
    ptr, u = C.c_void_p, C.c_uint
    func.argtypes = [
        C.POINTER(ptr),
        C.c_char_p,
        u,  # PTX and size
        ptr,
        ptr,
        ptr,
        u,  # positions, normals, IDs, triangle count
        ptr,
        u,
        ptr,
        u,
        ptr,  # materials, lights, scene
        u,
        u,
        u,
        u,
        u,
        u,
        u,  # dimensions, samples, depth, seed, denoise, device
        ptr,
        C.POINTER(Stats),
    ]
    func.restype = C.c_int
    close = lib.bob_optix_close_v1
    close.argtypes = [C.POINTER(ptr)]
    close.restype = C.c_int
    return func, ptx, close


def trace(data, w, h, spp, depth, denoise, device, renderer, session):
    import numpy as np

    from setup_scene import prepare

    normals, mats, lights, scene, warnings = prepare(data, w, h)
    verts = np.ascontiguousarray(data["vertices"], dtype=np.float32)
    ids = np.ascontiguousarray(data["ids"], dtype=np.uint32)
    n = len(ids)
    if ids.shape != (n,) or verts.shape != (3 * n, 3) or normals.shape != (6 * n, 3):
        raise ValueError("Invalid geometry dimensions")
    if scene.shape != (12, 4) or mats.shape[1:] != (4, 4) or lights.shape[1:] != (4, 4):
        raise ValueError("Invalid scene buffer shapes")
    for array in (verts, normals, scene, mats, lights):
        if array.dtype != np.float32 or not array.flags.c_contiguous:
            raise ValueError("Expected contiguous float32 buffers")
    cfg = data["render"]
    seed = int(cfg.get("seed", 1)) & 0xFFFFFFFF
    curve = str(cfg.get("tonemap", "aces")).lower()
    mode = {"agx": 1, "filmic": 2, "linear": 3, "none": 3, "standard": 3}.get(curve, 0)
    exposure = float(cfg.get("exposure", 0))
    if not -100 <= exposure <= 100:
        raise ValueError("Exposure must be finite and between -100 and 100")
    scene[10] = [2**exposure, mode, 0, 1]
    if scene[9, 0]:
        warnings.append("Transmission and alpha shadows use a simplified model.")

    render, ptx, _ = renderer
    result = np.empty((h, w, 4), np.float32)
    stats = Stats()
    status = render(
        C.byref(session),
        ptx,
        len(ptx),
        verts.ctypes.data,
        normals.ctypes.data,
        ids.ctypes.data,
        n,
        mats.ctypes.data,
        len(mats),
        lights.ctypes.data,
        len(lights),
        scene.ctypes.data,
        w,
        h,
        spp,
        depth,
        seed,
        int(denoise),
        device,
        result.ctypes.data,
        C.byref(stats),
    )
    if status:
        detail = stats.error.decode(errors="replace")
        if "OPTIX_ERROR_ENTRY_SYMBOL_NOT_FOUND" in detail:
            detail += (
                " Check the NVIDIA OptiX driver. On Windows, build and run the GPU tool "
                "with native Windows Python and keep only Bob in WSL."
            )
        raise RuntimeError(detail)
    if not np.isfinite(result).all():
        raise RuntimeError("Non-finite GPU output")
    report = {
        "backend": "NVIDIA OptiX",
        "device": stats.device.decode(),
        "compute": f"{stats.major}.{stats.minor}",
        "ordinal": stats.ordinal,
        "triangles": n,
        "lights": len(lights),
        "width": w,
        "height": h,
        "spp": spp,
        "bounces": depth,
        "seed": seed,
        "denoise": denoise,
        "warnings": list(dict.fromkeys(data["warnings"] + warnings)),
    }
    report.update({key: round(getattr(stats, key), 3) for key in TIMINGS})
    report["render_ms"] = round(sum(getattr(stats, key) for key in TIMINGS[1:]), 3)
    report["tonemap_copy_ms"] = report.pop("copy_ms")
    report["modeling"] = data.get("modeling", {"device": "CPU", "operation": "Bob eval"})
    return result, report


def frame_options(cfg, args):
    size = args.size.lower().split("x") if args.size else cfg.get("size", (640, 480))
    w, h = map(int, size)
    spp = args.spp if args.spp is not None else int(cfg.get("spp", 32))
    depth = int(cfg.get("bounces", 6))
    if not (0 < w <= 16384 and 0 < h <= 16384 and w * h <= 67108864):
        raise ValueError("Expected positive dimensions up to 16384 and at most 64 Mi pixels")
    if not (1 <= spp <= 65536 and 0 <= depth <= 64):
        raise ValueError("Expected 1-65536 samples and 0-64 bounces")
    denoise = bool(cfg.get("denoise", True)) and spp < 4096 and not args.no_denoise
    return w, h, spp, depth, denoise


class Pool:
    """One OptiX session shared by at most max_jobs consecutive jobs.

    Only the CUDA context, OptiX pipeline and denoiser persist. Scenes, geometry
    and images are rebuilt for every frame. The session closes when the job
    budget is spent, the device changes, or a GPU error occurs.
    """

    def __init__(self, max_jobs=1):
        self.max_jobs = max_jobs
        self.renderer = None
        self.handle = C.c_void_p()
        self.device = None
        self.jobs = 0
        self.opens = 0

    def begin(self, device):
        """Start a job and report whether it inherits an open session."""
        if self.handle.value and device != self.device:
            self.close()
        self.device = device
        self.jobs += 1
        return bool(self.handle.value)

    def trace(self, data, *options):
        if self.renderer is None:
            self.renderer = load_renderer()
        was_open = bool(self.handle.value)
        try:
            return trace(data, *options, self.device, self.renderer, self.handle)
        except RuntimeError:
            # A failed launch may leave the session half-built. Start clean.
            self.close(quiet=True)
            raise
        finally:
            self.opens += bool(self.handle.value) and not was_open

    def end(self):
        if self.jobs >= self.max_jobs:
            self.close()

    def close(self, quiet=False):
        self.jobs = 0
        if self.renderer and self.renderer[2](C.byref(self.handle)) and not quiet:
            raise RuntimeError("Cannot close the OptiX session")


def render_job(args, pool):
    if args.size and not re.fullmatch(r"\d+[xX]\d+", args.size):
        raise ValueError("Use --size WIDTHxHEIGHT")

    from animation import render_animation

    def frame(data):
        return pool.trace(data, *frame_options(data["render"], args))

    reader = partial(scene_for_render, device=args.device, require_model=args.gpu_model)
    return render_animation(
        args.script,
        args.out.absolute(),
        frame,
        frames=args.frames,
        fps=args.fps,
        scene_reader=reader,
    )


def run(args):
    if not 0 <= args.device <= 0x7FFFFFFF:
        raise ValueError("Expected a nonnegative CUDA device index up to 2147483647")
    if args.command == "eval":
        return export_model(args.script, args.out.absolute(), args.device)
    pool = Pool()
    pool.begin(args.device)
    try:
        report = render_job(args, pool)
    except BaseException:
        pool.close(quiet=True)
        raise
    pool.close()
    return report


JOB_KEYS = {
    "script": str,
    "out": str,
    "size": str,
    "spp": int,
    "frames": int,
    "fps": int,
    "no_denoise": bool,
    "gpu_model": bool,
    "device": int,
}


def read_jobs(source, args):
    """Parse and validate every job before any of them runs."""
    text = sys.stdin.read() if source == "-" else Path(source).read_text(encoding="utf-8")
    jobs, outputs = [], set()
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError as exc:
            raise ValueError(f"jobs line {number}: invalid JSON") from exc
        if not isinstance(item, dict) or not {"script", "out"} <= item.keys():
            raise ValueError(f"jobs line {number}: expected an object with script and out")
        for key, value in item.items():
            kind = JOB_KEYS.get(key)
            if kind is None or type(value) is not kind:
                raise ValueError(f"jobs line {number}: bad or unknown key {key!r}")
        job = argparse.Namespace(**{**vars(args), **item})
        job.script, job.out = Path(item["script"]), Path(item["out"])
        if not 0 <= job.device <= 0x7FFFFFFF:
            raise ValueError(f"jobs line {number}: expected a nonnegative CUDA device index")
        key = job.out.absolute()
        if key in outputs:
            raise ValueError(f"jobs line {number}: output {item['out']} repeats an earlier job")
        outputs.add(key)
        jobs.append(job)
    if not jobs:
        raise ValueError("The jobs file is empty")
    return jobs


JOB_ERRORS = (
    ImportError,
    ValueError,
    TypeError,
    RuntimeError,
    OSError,
    ArithmeticError,
    MemoryError,
    LookupError,
    AttributeError,
)


def run_jobs(args, emit):
    """Run independent jobs in order on one pool. A failed job never stops the rest."""
    start = time.perf_counter()
    jobs = read_jobs(args.jobs, args)
    pool, failed, fatal = Pool(max(args.reuse_session, 1)), 0, False
    native = hasattr(sys, "_bob_gpu_handle")
    for index, job in enumerate(jobs):
        try:
            reused = pool.begin(job.device)
            report = render_job(job, pool)
            report.update(
                native=native, job=index, script=str(job.script), session={"reused": reused}
            )
        except JOB_ERRORS as err:
            report = {"ok": False, "job": index, "script": str(job.script), "error": str(err)}
            failed += 1
        try:
            pool.end()
        except RuntimeError as err:
            # A session that will not close blocks every later job.
            fatal = True
            failed += len(jobs) - index - 1 + report["ok"]
            report.update(ok=False, error=f"{report.get('error', '')} {err}; later jobs skipped")
        emit(report)
        if fatal:
            break
    try:
        pool.close(quiet=fatal)
    except RuntimeError:
        failed += 1
    emit(
        {
            "ok": not failed,
            "summary": True,
            "jobs": len(jobs),
            "failed": failed,
            "session_inits": pool.opens,
            "elapsed_ms": round(1000 * (time.perf_counter() - start), 3),
        }
    )
    return failed


def main(argv=None, command=None):
    # The standalone build retains the original no-subcommand still syntax.
    argv = list(sys.argv[1:] if argv is None else argv)
    if command is None:
        command = argv.pop(0) if argv and argv[0] in {"render", "eval"} else "render"
    desc = __doc__ if command == "render" else "Build terrain, patterns or Booleans on CUDA."
    native = hasattr(sys, "_bob_gpu_handle")
    prog = f"bob {command} --gpu" if native else f"bob_gpu.py {command}"
    parser = argparse.ArgumentParser(description=desc, prog=prog, allow_abbrev=False)
    parser.add_argument(
        "--device", type=int, default=0, help="visible CUDA device index (default 0)"
    )
    if command == "render":
        parser.add_argument("--size", metavar="WxH", help="override the image size")
        parser.add_argument("--spp", type=int, help="override samples per pixel")
        parser.add_argument("--frames", type=int, help="override frame count")
        parser.add_argument("--fps", type=int, help="override frames per second")
        parser.add_argument("--no-denoise", action="store_true", help="disable OptiX denoising")
        parser.add_argument(
            "--gpu-model",
            action="store_true",
            help="require CUDA terrain, pattern or Boolean generation",
        )
        parser.add_argument(
            "--jobs",
            metavar="FILE",
            help="run the JSON-lines jobs in FILE (or - for stdin) in this process",
        )
        parser.add_argument(
            "--reuse-session",
            metavar="N",
            type=int,
            default=0,
            help="with --jobs, share one OptiX session across up to N consecutive jobs",
        )
    parser.add_argument(
        "--json", action="store_true", help="report timings, device and warnings as JSON"
    )
    parser.add_argument("--out", "-o", type=Path, help="destination file")
    parser.add_argument("script", type=Path, nargs="?", help="input Bob script")
    args = parser.parse_args(argv)
    args.command = command
    batch = getattr(args, "jobs", None) is not None
    if batch:
        if args.out or args.script:
            parser.error("--jobs takes its script and out from the job lines")
        if not 0 <= args.reuse_session <= 1_000_000:
            parser.error("--reuse-session expects 0 to 1000000")
    elif getattr(args, "reuse_session", 0):
        parser.error("--reuse-session needs --jobs")
    elif args.out is None or args.script is None:
        parser.error("the following arguments are required: --out/-o, script")
    if batch:
        try:
            if not 0 <= args.device <= 0x7FFFFFFF:
                raise ValueError("Expected a nonnegative CUDA device index up to 2147483647")
            if args.size and not re.fullmatch(r"\d+[xX]\d+", args.size):
                raise ValueError("Use --size WIDTHxHEIGHT")
            return 1 if run_jobs(args, lambda r: print(json.dumps(r), flush=True)) else 0
        except JOB_ERRORS as err:
            print(json.dumps({"ok": False, "error": str(err)}))
            return 1
    try:
        report = run(args)
    except (
        ImportError,
        ValueError,
        TypeError,
        RuntimeError,
        OSError,
        ArithmeticError,
        MemoryError,
        LookupError,
        AttributeError,
    ) as err:
        if args.json:
            print(json.dumps({"ok": False, "error": str(err)}))
        else:
            print("GPU job failed:", err, file=sys.stderr)
        return 1
    report["native"] = native
    if args.json:
        print(json.dumps(report))
    else:
        for msg in report["warnings"]:
            print("Warning:", msg, file=sys.stderr)
        print(f"{report['device']} | {report['backend']} | {report['triangles']} triangles")
        if command == "render":
            print(
                f"{report['width']}x{report['height']} | {report['spp']} spp | {report['frames']} frame(s) | Render {report['render_ms']:.1f} ms"
            )
        else:
            print(
                f"CUDA {report['modeling']['operation']} | Compute {report['modeling']['compute_ms']:.2f} ms"
            )
        print(f"Total {report['elapsed_ms']:.1f} ms | {report['output']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
