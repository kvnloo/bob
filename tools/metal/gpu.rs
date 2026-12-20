//! Translate the evaluated Bob scene to the packed buffers in shaders/Shared.metal.
//! No intermediate files or second interpretation of the .pipe language.
use super::{Cam, Ctx, Image, Material, RLight, Real, RenderSettings, V3};
use std::ffi::{c_char, c_void};
use std::mem::size_of_val;
use std::slice;

// Compile once per process via Metal. A built binary is independent of the source tree.
const SOURCE: &str = concat!(
    include_str!("shaders/Shared.metal"),
    "\n",
    include_str!("shaders/Random.metal"),
    "\n",
    include_str!("shaders/BSDF.metal"),
    "\n",
    include_str!("shaders/Materials.metal"),
    "\n",
    include_str!("shaders/Lights.metal"),
    "\n",
    include_str!("shaders/Intersect.metal"),
    "\n",
    include_str!("shaders/Trace.metal"),
    "\n",
    include_str!("shaders/Denoise.metal"),
    "\n",
    include_str!("shaders/Finish.metal"),
    "\n\0"
);

type F4 = [f32; 4];
type U4 = [u32; 4];

#[repr(C)]
struct Config {
    camera: [F4; 4],
    params: F4,
    frame: U4,
    counts: U4,
    options: U4,
    world: [F4; 7],
    image: U4,
}

#[repr(C)]
struct RawMat {
    fields: [F4; 11],
    images: U4,
}

#[repr(C)]
struct Emitter {
    tri: u32,
    cdf: f32,
    lum: f32,
    pad: f32,
}

#[repr(C)]
struct Blob {
    bytes: *const c_void,
    length: usize,
}

#[repr(C)]
struct Timings {
    build_ms: f64,
    trace_ms: f64,
    finish_ms: f64,
    name: [u8; 128],
}

const _: () = {
    assert!(std::mem::size_of::<Config>() == 256);
    assert!(std::mem::size_of::<RawMat>() == 192);
    assert!(std::mem::size_of::<Emitter>() == 16);
};

extern "C" {
    fn bob_device(name: *mut u8, capacity: usize) -> i32;
    fn bob_render(
        source: *const c_char,
        buffers: *const Blob,
        settings: *const f32,
        denoise: u32,
        rgba: *mut u8,
        timings: *mut Timings,
        error: *mut u8,
        error_cap: usize,
    ) -> i32;
}

fn text(buf: &[u8]) -> String {
    let n = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
    String::from_utf8_lossy(&buf[..n]).into_owned()
}

pub fn device() -> Result<String, String> {
    let mut name = [0; 256];
    // SAFETY: bob_device writes at most name.len() bytes and retains no references.
    match unsafe { bob_device(name.as_mut_ptr(), name.len()) } {
        0 => Ok(text(&name)),
        _ => Err(text(&name)),
    }
}

fn blob<T>(v: &[T]) -> Blob {
    Blob { bytes: v.as_ptr().cast(), length: size_of_val(v) }
}

fn xyz(v: V3, w: f32) -> F4 {
    [v.x.to_f32(), v.y.to_f32(), v.z.to_f32(), w]
}

fn f4(x: Real, y: Real, z: Real, w: Real) -> F4 {
    [x.to_f32(), y.to_f32(), z.to_f32(), w.to_f32()]
}

fn material(m: &Material, tex: (V3, Real)) -> RawMat {
    RawMat {
        fields: [
            xyz(m.color, m.alpha.to_f32()),
            xyz(m.color2, m.shader_scale.to_f32()),
            xyz(m.emissive.mul(m.emission_strength), m.lit.to_f32()),
            f4(m.metallic, m.roughness, m.transmission, m.ior),
            f4(m.clearcoat, m.sheen, m.aniso, m.depth),
            [m.sk as f32, m.bump.to_f32(), m.snow.to_f32(), m.tscale.to_f32()],
            xyz(m.fx, m.sss.to_f32()),
            xyz(m.edge, 0.0),
            xyz(tex.0, tex.1.to_f32()),
            xyz(m.sss_radius, 0.0),
            xyz(m.sss_color, 0.0),
        ],
        images: [m.ti[0] as u32, m.ti[1] as u32, m.ti[2] as u32, 0],
    }
}

fn light(l: &RLight) -> [F4; 7] {
    [
        xyz(l.pos, l.kind as f32),
        xyz(l.dir, l.size.to_f32()),
        xyz(l.t, l.radius.to_f32()),
        xyz(l.b, l.cos_max.to_f32()),
        xyz(l.color, l.power.to_f32()),
        xyz(l.le, if l.camera { 1.0 } else { 0.0 }),
        [l.cos_out.to_f32(), l.cos_in.to_f32(), 0.0, 0.0],
    ]
}

// Avoid silently turning a small object at a large world offset into a plane.
pub(super) fn check_bounds(lo: V3, hi: V3) -> Result<(), String> {
    let size = hi.sub(lo);
    for axis in 0..3 {
        if size.axis(axis) > size.max_comp() * 1e-9 && lo.axis(axis).to_f32() == hi.axis(axis).to_f32() {
            return Err("Metal would flatten a mesh at these coordinates. Move the scene closer to the origin or use --cpu.".to_owned());
        }
    }
    Ok(())
}

pub(super) fn render(
    ctx: &Ctx,
    cam: &Cam,
    rs: &RenderSettings,
    [w, h, spp]: [usize; 3],
    exposure: f64,
    bloom: Real,
    nlights: usize,
) -> Result<Image, String> {
    let bounces = u32::try_from(ctx.bounces).map_err(|_| "Metal bounce count exceeds 32 bits".to_owned())?;
    // A box blur's radius scales with the image height. The total-pixel
    // budget alone permits very thin images with hundreds of thousands of
    // taps per pixel, which would stall a single GPU submission.
    if bloom.0 > 0.0 && h > 16_384 {
        return Err("Metal bloom supports heights up to 16384. Set render(bloom=0) or use --cpu.".to_owned());
    }
    let bvh = ctx.bvh;
    let n = bvh.tris.len();
    if n > u32::MAX as usize / 3 || ctx.edges.len() > u32::MAX as usize {
        return Err("Metal triangle or edge index exceeds 32 bits".to_owned());
    }
    let mut vertices = Vec::with_capacity(n * 3);
    for t in &bvh.tris {
        for p in [t.p0, t.p0.add(t.e1), t.p0.add(t.e2)] {
            let v = xyz(p, 0.0);
            if !v.iter().all(|x| x.is_finite()) {
                return Err("Metal requires finite single-precision coordinates".to_owned());
            }
            vertices.push(v);
        }
    }
    let attrs: Vec<_> = bvh
        .attrs
        .iter()
        .map(|a| [xyz(a.n0, f32::from_bits(a.mat)), xyz(a.n1, f32::from_bits(a.edge)), xyz(a.n2, 0.0)])
        .collect();
    let edges: Vec<_> = ctx.edges.iter().map(|&v| xyz(v, 0.0)).collect();
    let materials: Vec<_> = ctx.mats.iter().zip(ctx.tex).map(|(m, &t)| material(m, t)).collect();
    let lights: Vec<_> = ctx.lights.iter().map(light).collect();
    let emitters: Vec<_> = ctx
        .emit_tri
        .iter()
        .enumerate()
        .map(|(i, &tri)| Emitter { tri, cdf: ctx.emit_cdf[i].to_f32(), lum: ctx.emit_lum[i].to_f32(), pad: 0.0 })
        .collect();
    let mut images = Vec::new();
    let mut pixels = Vec::new();
    let mut hdri = [0; 4];
    for (i, img) in ctx.imgs.iter().enumerate() {
        let start = pixels.len();
        if start.saturating_add(img.px.len()) > u32::MAX as usize {
            return Err("Metal texture index exceeds 32 bits".to_owned());
        }
        let info = [img.w as u32, img.h as u32, start as u32, 0];
        images.push(info);
        let env = i + 1 == ctx.imgs.len() && !ctx.env.img.is_empty();
        if env {
            hdri = info;
        }
        pixels.extend(img.px.iter().enumerate().map(|(j, &p)| xyz(p, if env { ctx.env.cdf[j].to_f32() } else { 0.0 })));
    }
    if ctx.mats.iter().flat_map(|m| m.ti).any(|id| id as usize > images.len()) {
        return Err("missing texture referenced by a material".to_owned());
    }
    let world = ctx.world;
    let (ground_z, ground_id) = ctx.ground.map_or((0.0, u32::MAX), |(z, id)| (z.to_f32(), id as u32));
    let cfg = Config {
        camera: [
            xyz(cam.pos, cam.tan_half.to_f32()),
            xyz(cam.fwd, if cam.ortho { cam.ortho_h.to_f32() } else { 0.0 }),
            xyz(cam.right, cam.aperture.to_f32()),
            xyz(cam.up, cam.focus.to_f32()),
        ],
        params: [ground_z, ctx.clamp.to_f32(), ctx.pix.to_f32(), ctx.emit_total.to_f32()],
        frame: [w as u32, h as u32, spp as u32, bounces],
        counts: [ground_id, lights.len() as u32, emitters.len() as u32, n as u32],
        options: [rs.seed as u32, (rs.seed >> 32) as u32, ctx.opaque.iter().all(|&x| x) as u32, 0],
        world: [
            xyz(world.top, world.strength.to_f32()),
            xyz(world.horizon, world.physical.to_f32()),
            xyz(world.bottom, world.fog.to_f32()),
            xyz(world.sun_dir, world.sun_strength.to_f32()),
            xyz(world.glow, world.glow_height.to_f32()),
            xyz(world.fog_color, world.fog_height.to_f32()),
            [ctx.env.rot.to_f32(), 0.0, 0.0, 0.0],
        ],
        image: hdri,
    };
    let buffers = [
        blob(slice::from_ref(&cfg)),
        blob(&vertices),
        blob(&attrs),
        blob(&edges),
        blob(&materials),
        blob(&lights),
        blob(&emitters),
        blob(&images),
        blob(&pixels),
    ];
    let settings = [exposure as f32, rs.tonemap as f32, bloom.to_f32().min(1.0), rs.lens.to_f32()];
    let mut rgba = vec![0u8; w * h * 4];
    let mut timing = Timings { build_ms: 0.0, trace_ms: 0.0, finish_ms: 0.0, name: [0; 128] };
    let mut err = [0; 16384];
    // SAFETY: all nine buffers are live and contain only contiguous initialized
    // scalar data. Bridge.m copies the inputs, waits for completion and returns
    // exactly width * height RGBA pixels before any of these values can be dropped.
    let status = unsafe {
        bob_render(
            SOURCE.as_ptr().cast(),
            buffers.as_ptr(),
            settings.as_ptr(),
            (rs.denoise && spp < 4096) as u32,
            rgba.as_mut_ptr(),
            &mut timing,
            err.as_mut_ptr(),
            err.len(),
        )
    };
    if status != 0 {
        return Err(format!("Metal: {} (use --cpu for the reference renderer)", text(&err)));
    }
    let mut rgb = Vec::with_capacity(w * h * 3);
    for p in rgba.chunks_exact(4) {
        rgb.extend_from_slice(&p[..3]);
    }
    let stats = format!(
        "render backend=metal {w}x{h} spp={spp} bounces={} tris={n} lights={nlights} device=\"{}\" as={:.3}ms trace={:.3}ms finish={:.3}ms",
        ctx.bounces, text(&timing.name), timing.build_ms, timing.trace_ms, timing.finish_ms
    );
    Ok(Image { w, h, rgb, a: Vec::new(), stats })
}
