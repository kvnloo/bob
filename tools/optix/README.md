# CUDA Modeling And OptiX Rendering

This experimental build adds an opt-in GPU path alongside stock Bob.
The Windows `bob.exe` links the CUDA driver and OptiX host code into the
executable and embeds CPython for scene reading, mesh export and image encoding.
It calls the Linux Bob evaluator under WSL for the language, source solids and
CPU operations. It still needs that evaluator. The regular Bob build, installer
and default dependencies are unchanged.

| Windows Command | Geometry | Output |
| --- | --- | --- |
| `bob.exe render --gpu` | Bob on CPU | OptiX still or animation |
| `bob.exe render --gpu --gpu-model` | Bob plus a supported CUDA operation | OptiX still or animation |
| `bob.exe eval --gpu` | Bob plus a supported CUDA operation | STL, OBJ or GLB |
| Commands without `--gpu` | Stock Bob in WSL | Stock Bob formats and options |

GPU commands accept one script file and one `--out` path. They fail on
unavailable devices or unsupported modeling requests. Use stock Bob for
stdin, multiple exports or full CPU renderer fidelity.

## Build On Windows

Use a native x64 Visual Studio developer PowerShell with CMake 3.20+, Ninja
and a CUDA-compatible C++17 compiler. Install the following prerequisites.

- [Bob](../../README.md) in the default WSL distribution at
  `~/.local/bin/bob` or set `BOB` to its absolute Linux path.
- A Turing or newer NVIDIA GPU, an [OptiX 9.1 compatible driver](https://forums.developer.nvidia.com/t/optix-9-1-release/354119)
  (R590 or newer) and a Windows CUDA Toolkit with `nvcc` supported by that driver.
- Windows x64 CPython 3.11+ with development files. Keep the matching Python
  DLL on `PATH` when running the executable and install NumPy and Pillow into
  that Python installation. The executable does not bundle Python.

From the repository root, build into a separate directory. If you already
have the [OptiX 9.1 headers](https://github.com/NVIDIA/optix-dev/tree/v9.1.0),
skip the clone and point `OPTIX_INCLUDE_DIR` at the directory containing `optix.h`.

```powershell
git clone --branch v9.1.0 --depth 1 https://github.com/NVIDIA/optix-dev.git ../optix-dev
python -m pip install -r tools/optix/requirements.txt
cmake -S tools/optix -B tools/optix/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DBOB_NATIVE=ON "-DPython3_EXECUTABLE=$(python -c 'import sys; print(sys.executable)')" "-DOPTIX_INCLUDE_DIR=$((Resolve-Path ../optix-dev/include).Path)"
cmake --build tools/optix/build
cmake --install tools/optix/build --prefix tools/optix/build/install
$bob = (Resolve-Path tools/optix/build/install/bob.exe).Path
& $bob version
```

Keep `bob.exe`, all eight PTX files and `runtime/` together. Run the Windows
build from a folder accessible to WSL. `version` reports the core evaluator's
version. The `native` field of a GPU job's JSON report identifies the executable.

## Render Stills And Animations

```powershell
& $bob render --gpu --size 1920x1080 --spp 128 --json --out still.png examples/rounded_edges.pipe
& $bob render --gpu --frames 20 --fps 20 --out spin.gif examples/animation.pipe
& $bob render --gpu --out movie.y4m examples/animation.pipe
& $bob render --gpu --frames 8 --out shot.png examples/animation.pipe
```

- `--device` selects the zero-based index after CUDA visibility filtering.
  The default is 0. `--size`, `--spp`, `--frames` and `--fps` override the
  script. `--no-denoise` disables OptiX HDR denoising. It is also disabled
  at 4096 samples per pixel and above.
- The evaluator runs for each frame with Bob's time variables. The renderer
  rebuilds geometry and reuses one OptiX session per animation. Frames are
  encoded incrementally. Allow disk space for the complete staged output.
  After encoding, each destination is replaced individually.
- `--jobs FILE` (or `-`) runs independent renders in one process. Each line is a
  JSON object with `script` and `out`, and optionally `size`, `spp`, `frames`,
  `fps`, `no_denoise`, `gpu_model` and `device`. The command-line flags are
  defaults. Each job prints one JSON line, in file order, then a summary line.
  A failed job does not stop later ones. `--reuse-session N` shares one OptiX
  session across up to N consecutive jobs, and is off by default. The session
  closes after N jobs, on a device change, and after any GPU error. Only the
  device context persists. Every job re-evaluates and re-renders its own
  script. `bench_jobs.py` compares cold launches, an in-process batch and
  reuse on one jobs file.
- A one-frame PNG keeps its name. A longer sequence writes `shot_0000.png`,
  `shot_0001.png` and so on. Looping GIF uses a shared dithered palette and
  centisecond delays rounded down with a 20 ms minimum. Y4M is full-range
  4:2:0 video. GIF and Y4M require constant dimensions.
- `--json` reports device, geometry, settings, warnings and timings in
  milliseconds. Check `modeling` for the actual operation and `frame_reports`
  for individual frames. `render_ms` sums acceleration structure construction,
  tracing, optional denoising, tone mapping and transfer. `elapsed_ms` includes
  scene evaluation, initialization and encoding. Time the whole process to
  include startup and imports. Small jobs can finish faster on CPU.

## Generate Meshes On CUDA

```powershell
'land = terrain(40,30,8,res=512,octaves=12,seed=3,ridged=true,falloff=.15,flat=(-6,-6,3))' | Set-Content -Encoding ascii hill.pipe
'part = box(.01,.02,.03) | array(5,(.1,0,0))' | Set-Content -Encoding ascii row.pipe
'part = box(.01,.02,.03) | radial(6,r=.2+.01*sin(radians(360*frame/frames)))' | Set-Content -Encoding ascii ring.pipe
& $bob eval --gpu --json --out hill.stl hill.pipe
& $bob eval --gpu --out row.obj row.pipe
& $bob eval --gpu --out ring.glb ring.pipe
& $bob render --gpu --gpu-model --frames 12 --fps 12 --out ring.gif ring.pipe
& $bob render --gpu --gpu-model --out mountain.png examples/terrain_mountains.pipe
```

- **Terrain.** Use one named, independent `terrain(...)` with literal
  arguments, resolution 2–2048 and an optional `| mat(...)`. The reader
  evaluates a low-resolution stand-in for settings and material. CUDA
  samples noise, normalizes and shapes elevations and generates mesh
  triangles. CPU code handles boundary cases and final packing. Avoid
  references to the terrain elsewhere, functions, deletions and subsequent
  modeling steps. Unrelated visible solids are allowed for rendering.
- **Patterns.** End one visible, watertight, single-material part with
  `| array(n, step)` or `| radial(n, r=..., axis=z)`. Bob evaluates the
  source part and arguments. CUDA transforms vertices and normals for
  1–256 copies with up to 8,388,608 output triangles. Conservative bounds
  must be strictly separated. Touching or overlapping copies need Bob's
  CPU Boolean union. For overlapping boxes, use the explicit Boolean path below.
- **Export.** Use a single visible solid. The CPU writes binary STL,
  geometry-only OBJ or a single GLB mesh with normals and a base material.
  GLB export omits scene lights and cameras. Terrain smoothing is approximate.

## CUDA Booleans

Use one terminal `| cut(...)`, `| add(...)` or `| intersect(...)` on a named
solid. The reader evaluates the two source solids and placement expressions
in Bob, then sends the Boolean operation to CUDA. For example, save the
following as `plate.pipe` to test 576 through-holes.

```text
n = 24
_holes = [(x*12,y*12,0) for x in range(n) for y in range(n)]
plate = box(12*n,12*n,5,at=(6*(n-1),6*(n-1),0))
  | cut(cyl(3,7,segs=48),at=_holes)
```

```powershell
& $bob eval --json --out cpu.stl plate.pipe
& $bob eval --gpu --json --out gpu.stl plate.pipe
& $bob render --gpu --gpu-model --out plate.png plate.pipe
```

- **Boxes.** Try `cut(box(5,6,7),at=_holes)`, `add(box(5,6,7),at=_holes)`
  or `intersect(box(5,6,7),at=_holes)`. The base and tool must be axis-aligned
  boxes. The grid planes are the actual face coordinates. CUDA classifies
  the intervals between them, checks topology and emits the exposed faces.
  Empty, ambiguous and non-manifold results are rejected. The grid limit is
  16,777,216 cells. Many distinct coordinates can exhaust it.
- **Through-cuts.** A vertical convex tool, such as a cylinder, must extend
  past both Z faces of a rectangular plate. Rounded vertical corners are
  allowed if each stays inside its corner cell. Hole centers must form a
  complete regular XY grid. Each hole must clear its cell edges and plate
  boundary. CPU code plans shared seams. CUDA triangulates the caps and
  emits the inner and outer walls. Outline precision follows Bob's float32 GLB.
- **Script limits.** Use one visible result, one material per operand and
  at most 65,536 tool placements and 8,388,608 output triangles. An isolated
  `array(...)` tool can be combined with `at=`. Optional `align_z0(z)`,
  positive uniform `scale(s)` and a final `mat(...)` may follow. Avoid custom
  functions, deletion and references to the result. The output uses flat
  face normals and may have different tessellation from stock Bob.

The speedup depends on operation and batch size. For small jobs CUDA startup
and transfers often cost more than the CPU Boolean. Use regular `eval` or
`render --gpu` for scripts outside the supported subset. The latter keeps
OptiX rendering enabled.

## General Curved Mesh Booleans

Use `add` (union), `cut` (difference) and `intersect` on closed solids with
arbitrary orientations and multiple shells. You can chain adjacent operations.
For example, save this as `joint.pipe`.

```text
p = sphere(2)
  | add(sphere(1.6,at=(1,0,0)))
  | cut(cyl(.4,6,rot=(30,9,4)))
  | mat("aluminum")
```

For a dense test, save the following as `grid.pipe`. This crosses two sets
of 24 rods at different elevations. Replace `add` with `cut` or `intersect`
to test the other operations. Change `n` to 128 to halve the segments.

```text
n = 256
_a = [(.00019,.00617*(i-11.5),-.00027) for i in range(24)]
_b = [(.00587*(j-11.5),-.00013,.00098) for j in range(24)]
p = cyl(.00203,.220,segs=n,rot=(0,90,7.63),at=_a)
  | add(cyl(.00169,.2217,segs=n,rot=(0,90,96.71),at=_b))
```

```powershell
& $bob eval --json --out cpu.stl grid.pipe
& $bob eval --gpu --json --out gpu.stl grid.pipe
& $bob render --gpu --gpu-model --json --out joint.png joint.pipe
```

Bob evaluates operand expressions and tessellates the source solids on the
CPU. The host reads the scene and supplies two triangle arrays. CUDA indexes
identical positions in double precision, checks each input, pairs directed
edges and builds a bounding volume hierarchy (BVH) per operand. Sorting
triangle bounds by Morton code leaves the original face indices intact.

CUDA classifies vertices by ray parity, finds edge/triangle intersections in
both directions and sorts them along each edge. It traces cut faces, assigns
holes to their enclosing rings and triangulates the resulting polygons.
Subtraction reverses the inner walls. Before downloading the result, CUDA
welds and compacts it at float32 precision. It checks for flipped triangles,
reversed or unpaired edges, disconnected vertex fans and nonpositive signed
volume. Accuracy depends on the input tessellation and scene GLB precision.

For an example with two large loops, save this as `bores.pipe` and use the
same export commands as for `grid.pipe`. Each of the two cut faces has 8,199
corners including bridges. Reducing `segs` to 520 makes a smaller test.

```text
p=box(.08,.08,.008) | cut(cyl(.0024,.024,segs=2048,rot=(5,6,7)),at=[(.016,0,0),(.025,0,0)])
```

- For `modeling.method` equal to `mesh`, read `preparation`, `assembly` and
  `validation` to see where each stage ran. For chains, use `modeling.steps`.
  `crossings` counts edge/face records. `large_loops` counts polygons completed
  by the cooperative CUDA triangulator.
- `preparation_ms` includes upload, indexing, input checks and BVH construction.
  `compute_ms` covers intersection queries. `assembly_ms` covers reconstruction.
  `copy_ms` records additional transfers for CPU fallback. `validation_ms`
  includes compaction, checks and the final download. `mesh_ms` includes device
  setup. Time the command through exit to include startup, operand evaluation
  and writing the file.
- CUDA clips polygons with up to 1,024 corners on one thread. Larger polygons
  use a block of 128 threads, up to 9,216 corners including bridges. The GPU
  bounds work on nested loops, bridge searches, clipping attempts and diagonal
  exchanges. Exceeding a limit or failing to triangulate triggers CPU assembly
  for that Boolean step and a warning. CUDA still checks the resulting mesh.
  A failed topology check stops the export.
- Use closed, consistently oriented, non-self-intersecting inputs. A contact
  retry can break a tie at a shared edge for connectivity only. CUDA restores
  positions on the original surfaces before output validation.
  Empty results, unstable contacts, coplanar overlaps and non-manifold outputs
  can fail. Use CPU Bob for these cases. The topology checks do not detect
  every self-intersection.
- Use one visible output and one material per operand. The first operation
  supports `at=` and up to 256 repeated tools with disjoint bounds. Place
  later tools inside their own expressions. The combined input and each
  output are limited to 8,388,608 triangles per step, with at most 2,097,152
  crossings. Each step reuses the previous result at mesh precision.
- Many crossings can favor CUDA. Small models and even highly tessellated
  pairs with a short intersection curve can be faster on CPU. The GPU path
  can produce more triangles, increasing memory use and file size. Compare
  the same script and output format on both paths.

## Curved Booleans For Gears And Pipe Tees

Two additional opt-in paths recognize specific `add`, `cut`, `cut` chains.
Bob evaluates the parameter expressions, material and scene settings.
The GPU works on the polygon chords at the specified resolution. It can
produce a different triangulation and shading from CPU Bob. Use the CPU
path for small models where GPU startup costs more than the Boolean work.

For a straight-tooth display gear, save this as `gear.pipe`.

```text
n = 2048
h = 10
_tooth = box(7,5,h,at=(26.5,0,0)) | bevel(vertical,.42,segs=3)
gear = cyl(25,h,segs=n)
  | add(radial(_tooth,16))
  | cut(cyl(6,h+2,segs=n))
  | cut(cone(5.9,7.1,1.2,segs=n,z0=h/2-.7))
  | align_z0(0) | scale(.001)
```

CUDA intersects the root polygon with both flanks of each tooth, builds
the beveled tips and joins the cylindrical bore to the conical countersink.
Use a centered blank, one isolated full-height tooth helper on +X with
vertical bevels and a through-bore. The tooth flanks must cross the root
away from root vertices, with clearance between teeth. The cone must widen
through the upper face and use the same segment count as the bore.

For a hollow perpendicular fitting, save this as `tee.pipe`.

```text
n = 2048
tee = cyl(12,72,axis=x,segs=n)
  | add(cyl(10,36,segs=n,z0=0))
  | cut(cyl(9,74,axis=x,segs=n))
  | cut(cyl(7,37,segs=n,z0=0))
  | align_z0(0) | scale(.001)
```

Use a centered X run and a narrower Z branch starting at zero. The branch
must clear the top of the run. Both bores must extend beyond the open ends.
The four cylinders need a common segment count divisible by four, up to
4096. The host sorts the Y coordinates where a profile changes slope.
CUDA computes the inner and outer intersections between those coordinates
and triangulates the walls and rims. The host compacts shared endpoints.

Use a single visible solid with the argument forms above. You can change
dimensions and segment counts, omit the alignment and positive uniform
scale, or append a material. These two specialized paths take precedence
over the mesh path. Custom functions and subsequent modeling steps remain
outside this subset.

```powershell
& $bob eval --json --out cpu.stl gear.pipe
& $bob eval --gpu --json --out gpu.stl gear.pipe
& $bob render --gpu --gpu-model --out tee.png tee.pipe
```

For default-device Windows GPU exports, CUDA initialization overlaps
interpreter startup. The reported modeling initialization time covers the
remaining wait and setup. Measure process launch through exit to include
all startup and teardown costs.

## Scene Support

The reader invokes `bob eval --json --scene` in a temporary directory, with a
120-second timeout per invocation. As with `--scene`, prefix helpers and cutters
with `_` to hide them. All other named solids are visible. The reader expects
Bob's own GLB layout. It inserts temporary `print` calls to recover settings
missing from GLB. The original script stays untouched. Redefining `print` can
prevent this step.

Supported features include perspective and orthographic cameras, depth of
field, metallic and rough materials, emission, rounded edges, a ground plane,
point, area, spot and sun lights, gradient skies and ACES, AgX, filmic and linear
tone curves. The GPU uses different sampling and denoising algorithms. Even
supported scenes can differ from the CPU reference.

Procedural shaders and textures use flat material colors. Glass, alpha shadows,
coatings and ground materials are approximate. HDRI and physical skies use a
gradient. Effects such as subsurface scattering, wear, fog, bloom and lens
imperfections are omitted. Check warnings and compare with the CPU renderer
when appearance matters. Warnings do not cover every possible difference.

## Shared Library On Linux Or Windows

The default CMake build supports a Python CLI. On Linux, use Bob on
`PATH` or set `BOB` to its executable. Use a native NVIDIA driver exposing
`libcuda.so.1` and, for rendering, `libnvoptix.so.1`. WSL can expose CUDA
without a working OptiX entry point (error 7805). In that case run the Windows
build for rendering. Use the same toolkit, headers and Python packages as above
for your platform. From the repository root with the headers in the adjacent directory, run

```sh
python -m pip install -r tools/optix/requirements.txt
cmake -S tools/optix -B tools/optix/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DOPTIX_INCLUDE_DIR="$PWD/../optix-dev/include"
cmake --build tools/optix/build
python tools/optix/bob_gpu.py render --out still.png examples/rounded_edges.pipe
python tools/optix/bob_gpu.py eval --out hill.stl hill.pipe
```

The Python CLI takes the same GPU options without the `--gpu` flag. The
`render` subcommand is optional. Keep `bob_optix.dll` or `bob_optix.so`
together with the PTX files. Set `BOB_OPTIX_BUILD_DIR` if using a different
trusted build directory.

## Tests

With the evaluator and Python packages installed, run the CPU checks from the
repository root.

```sh
python -B -W error -m unittest discover -s tools/optix -v
```

Set `BOB_TEST_OPTIX=1` to include GPU tests against the built library. To test
both the library and the installed Windows command, use the build above and run

```powershell
$env:BOB_TEST_OPTIX = '1'
$env:BOB_NATIVE_EXE = $bob
python -B -W error -m unittest discover -s tools/optix -v
```

The device tests exercise mesh data, Boolean topology and volume against Bob,
device selection, denoising and OptiX session reuse. The executable tests
cover moving cuts, CPU passthrough, file paths, output
preservation on errors and all supported mesh and animation formats.
