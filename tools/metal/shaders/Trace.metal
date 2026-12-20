// Port of Bob's path integrator. Each thread accumulates a bounded batch of
// samples for one pixel. All BSDFs and area densities use solid-angle PDFs.
inline float3 limit_energy(float3 v, float cap) {
    float peak = max3(v);
    return cap > 0.0f && peak > cap ? v * (cap / peak) : v;
}

inline LightSample emissive_sample(const thread Scene &sc, float3 p, thread Rng &rng) {
    float total = sc.cfg->params.w;
    float x = rng.f() * total;
    uint lo = 0, hi = sc.cfg->counts.z - 1;
    while (lo < hi) {
        uint mid = lo + ((hi - lo) >> 1);
        if (sc.emitters[mid].cdf < x) lo = mid + 1;
        else hi = mid;
    }
    Emitter e = sc.emitters[lo];
    const device float4 *v = sc.vertices + e.tri * 3u;
    float u = sqrt(rng.f());
    float r = rng.f();
    float3 q = mix(v[0].xyz, mix(v[1].xyz, v[2].xyz, r), u);
    float3 dv = q - p;
    float dsq = dot(dv,dv);
    if (dsq < 1e-12f) return {};
    float dist = sqrt(dsq);
    float3 wi = dv / dist;
    float3 ng = geometric_normal(sc, e.tri);
    float co = -dot(ng,wi);
    if (co <= 1e-6f) return {};
    float pdf = e.lum * dsq / (total * co);
    const device RawMat &raw = sc.materials[as_type<uint>(sc.attrs[e.tri].n0.w)];
    float3 le = raw.emission.xyz;
    if (raw.pattern.x != 0.0f) {
        float3 n = ng;
        le = eval_material(raw, q, n, ng, 0.0f, sc.info, sc.pixels).emit;
    }
    return {wi, dist * (1.0f - 1e-5f), le / pdf, pdf};
}

inline float3 direct_sample(const thread Scene &sc, const thread Mat &m, float3 p, float3 po,
                            float3 n, float3 ng, float3 wo, float3 probs,
                            thread Rng &rng, uint index) {
    LightSample ls;
    if (index < sc.cfg->counts.y) {
        ls = sample_light(sc.lights[index], p, rng);
    } else if (index == sc.cfg->counts.y && sc.cfg->world.image.x != 0u) {
        float3 wi = sample_env(sc.cfg->world, rng, sc.pixels);
        float pdf = env_pdf(sc.cfg->world, wi, sc.pixels);
        if (pdf <= 0.0f) return 0.0f;
        ls = {wi, 1e30f, environment(sc.cfg->world, wi, sc.pixels) / pdf, pdf};
    } else {
        ls = emissive_sample(sc,p,rng);
    }
    if (ls.dist <= 0.0f || dot(ls.wi,ng) <= 0.0f) return 0.0f;
    float3 f = eval_opaque(m, n, wo, ls.wi);
    if (max3(f) <= 0.0f) return 0.0f;
    float3 tr = visibility(sc, po, ls.wi, ls.dist);
    if (max3(tr) <= 0.0f) return 0.0f;
    float weight = ls.pdf > 0.0f ? power_heuristic(ls.pdf, pdf_opaque(m,n,wo,ls.wi,probs)) : 1.0f;
    return f * ls.radiance * tr * weight;
}

inline float3 sample_diffuse(float3 n, thread Rng &rng) {
    float2 r = rng.pair();
    return cosine_sample(n,r.x,r.y);
}

// Random-walk subsurface scattering, with a different mean free path per channel.
inline bool scatter(const thread Scene &sc, const device RawMat &raw, thread Mat &m,
                    thread Hit &s, thread float3 &n, thread float3 &wo,
                    thread float3 &beta, thread Rng &rng) {
    float weight = saturate(raw.fx.w) * (1.0f - m.metallic);
    if (rng.f() >= 0.5f * weight) {
        m.base *= 1.0f - weight;
        beta /= 1.0f - 0.5f * weight;
        return true;
    }
    float3 a = clamp(max3(raw.sssColor.xyz) > 0.0f ? raw.sssColor.xyz : m.base, 0.0f, 0.999f);
    float3 scale = 1.9f - a + 3.5f * (a - 0.8f) * (a - 0.8f);
    float3 extinction = 1.0f / max(raw.sssRadius.xyz * scale, 1e-7f);
    float3 sigma = extinction * (1.0f - exp(a * (-5.09406f + a * (2.61188f - a * 4.31805f))));
    float3 w = 1.0f - fresnel_dielectric(dot(n,wo),m.ior);
    float3 d = sample_diffuse(-s.ng, rng);
    float3 o = s.p - s.ng*epsilon_at(s.p);
    for (uint i = 0; i < 256; ++i) {
        uint k = min(uint(rng.f()*3.0f),2u);
        float dist = -log(1.0f - rng.f()) / extinction[k];
        Hit exit;
        bool hit = surface(sc, o, d, dist, exit);
        float3 tr = exp(-extinction * (hit ? exit.t : dist));
        if (hit) {
            beta *= w * tr * (6.0f / max(tr.x + tr.y + tr.z,1e-30f));
            s = exit;
            s.ng = -s.ng;
            s.n = n = wo = -s.n;
            m.lam = true;
            m.base = 1.0f;
            m.metallic = m.clearcoat = 0.0f;
            m.rough = m.asp = 1.0f;
            return true;
        }
        float3 pd = extinction * tr;
        w *= sigma * tr * (3.0f / max(pd.x + pd.y + pd.z,1e-30f));
        o += d * dist;
        float z = 1.0f - 2.0f * rng.f();
        float r = sqrt(max(1.0f-z*z, 0.0f));
        float angle = 2.0f * PI * rng.f();
        d = float3(r*cos(angle), r*sin(angle), z);
    }
    return false;
}

struct Branch {
    float3 origin, direction, weight, extinction;
    uint bounce;
};

// Keep the path loop out of the sample loop. With both inlined on an M5 Max,
// accumulated guide normals varied between repeated runs of the same scene.
// The repeatability test covers the final filtered image.
__attribute__((noinline)) float3 trace_path(const thread Scene &sc, float3 o, float3 d,
                         thread Rng &rng, thread float3 &albedo, thread float3 &normal) {
    constant Config &cfg = *sc.cfg;
    float3 L = 0.0f, beta = 1.0f, tint = 1.0f, extinction = 0.0f;
    float pdf = 0.0f, blur = 0.0f, travel = 0.0f;
    bool guide = true, opaque = false;
    uint bounce = 0, queued = 0, splits = 0;
    Branch pending[3];
    uint nSamples = cfg.counts.y + uint(cfg.world.image.x > 0) + uint(cfg.counts.z > 0);
    for (;;) {
        float seg = 0.0f;
        uint passes = 0;
        for (;;) {
            Hit s;
            bool found = surface(sc, o, d, 1e30f, s);
            float dist = found ? s.t : 1e30f;
            if (any(extinction != 0.0f)) beta *= exp(-extinction * dist);
            if (cfg.world.bottom.w > 0.0f) {
                fog(cfg.world, o, d, dist, L, beta);
                if (max3(beta) <= 0.0f) break;
            }
            float cap = bounce >= 2 ? cfg.params.y : 0.0f;
            bool counted = opaque && pdf == 0.0f;
            if (!counted) {
                for (uint i = 0; i < cfg.counts.y; ++i) {
                    const device Light &lt = sc.lights[i];
                    if (bounce == 0 && lt.le.w == 0.0f) continue;
                    float lpdf = hit_light(lt,o,d,dist,seg);
                    if (lpdf > 0.0f) {
                        float w = pdf > 0.0f ? power_heuristic(pdf,lpdf) : 1.0f;
                        L += limit_energy(beta * lt.le.xyz * w, cap);
                    }
                }
            }
            if (!found) {
                float3 skyColor = environment(cfg.world, d, sc.pixels);
                if (cfg.world.image.x == 0u || !counted) {
                    float w = cfg.world.image.x > 0u && pdf > 0.0f
                        ? power_heuristic(pdf, env_pdf(cfg.world,d,sc.pixels)) : 1.0f;
                    L += limit_energy(beta * skyColor * w, cap);
                }
                if (guide) {
                    albedo = tint * skyColor;
                    normal = -d;
                }
                break;
            }

            travel += dist;
            const device RawMat &raw = sc.materials[s.mat];
            float3 n = s.n;
            float fp = travel * cfg.params.z * (1.0f + 30.0f * blur);
            Mat m = eval_material(raw, s.p, n, d, fp, sc.info, sc.pixels);
            if (blur > 0.0f && m.transmission <= 0.0f) {
                m.rough = max(m.rough,blur);
                m.cc_a = max(m.cc_a,blur*blur);
            }
            if (dot(n,s.ng) < 0.0f) n = s.n;
            float eps = epsilon_at(s.p);
            if (m.alpha < 1.0f && (m.alpha <= 0.0f || rng.f() >= m.alpha)) {
                if (++passes > 64) break;
                seg += dist + eps;
                o = s.p + d * eps;
                continue;
            }
            if (raw.fx.z > 0.0f && bounce < 2) {
                float r = clamp(raw.tex.w * 0.5f, 0.005f, 0.2f);
                Hit occlusion;
                if (surface(sc,s.p + s.ng * eps,sample_diffuse(n,rng),r,occlusion)) {
                    float k = saturate(raw.fx.z * 2.0f * (1.0f - occlusion.t/r));
                    m.base *= mix(float3(1),float3(0.3f,0.26f,0.2f),k);
                    m.rough = mix(m.rough,1.0f,k);
                }
            }
            bool mirror = m.rough < 0.15f && (m.transmission > 0.5f || m.metallic > 0.5f || max3(m.base) < 0.03f);
            if (guide && (!mirror || bounce >= 3)) {
                albedo = tint*m.base;
                normal = n;
                guide = false;
            }
            if (max3(m.emit) > 0.0f && s.front && !counted) {
                float w = 1.0f;
                if (pdf > 0.0f && cfg.params.w > 0.0f) {
                    float dt = seg + dist;
                    float lpdf = lum(raw.emission.xyz)*dt*dt / (cfg.params.w*max(-dot(s.ng,d),1e-9f));
                    w = power_heuristic(pdf,lpdf);
                }
                L += limit_energy(beta*m.emit*w,cap);
            }
            if (bounce >= cfg.frame.w) break;
            passes = 0;
            seg = 0.0f;
            float3 wo = -d;
            if (m.transmission > 0.0f && rng.f() < m.transmission * (1.0f - m.metallic)) {
                float3 h = s.n;
                if (m.rough > 0.03f) {
                    float2 u = rng.pair();
                    h = ggx_sample_h(s.n,m.rough*m.rough,u.x,u.y);
                }
                float eta = s.front ? m.ior : 1.0f/m.ior;
                float ci = dot(wo,h);
                float fr = fresnel_dielectric(max(ci,0.0f),eta);
                float k = 1.0f/eta;
                float c2 = 1.0f - k*k*(1.0f-ci*ci);
                float3 reflected = unit(h*(2.0f*ci)-wo);
                float3 transmitted = unit(d*k+h*(k*ci-sqrt(max(0.0f,c2))));
                // Split the first three sharp dielectric interactions. Tracing
                // both directions keeps the sky's reflection on glass stable.
                bool split = !opaque && m.rough <= 0.03f && splits < 3u && fr > 0.0f && fr < 1.0f
                             && c2 >= 0.0f && dot(reflected,s.ng) > 0.0f && dot(transmitted,s.ng) < 0.0f;
                if (split) {
                    pending[queued++] = {s.p+reflected*eps, reflected, beta*fr, extinction, bounce+1};
                    ++splits;
                    beta *= (1.0f-fr);
                }
                if (!split && (rng.f() < fr || c2 < 0.0f)) {
                    if (dot(reflected,s.ng) <= 0.0f) break;
                    d = reflected;
                } else {
                    if (dot(transmitted,s.ng) >= 0.0f) break;
                    // Match render.rt: radiance scales by (n_i / n_t)^2 on transmission only.
                    beta *= k*k;
                    extinction = 0.0f;
                    if (s.front) {
                        if (raw.finish.w > 0.0f) extinction = -log(max(raw.color.xyz,1e-4f)) / raw.finish.w;
                        else beta *= m.base;
                        tint *= m.base;
                    }
                    d = transmitted;
                }
                o = s.p + d*eps;
                pdf = 0.0f;
                ++bounce;
                continue;
            }

            if (guide) tint *= mix(float3(0.04f), m.base, m.metallic);
            if (raw.fx.w > 0.0f && s.front && !scatter(sc,raw,m,s,n,wo,beta,rng)) break;
            float3 probs = lobe_probs(m,dot(n,wo));
            float3 po = s.p + s.ng * epsilon_at(s.p);
            for (uint j = 0; j < nSamples; ++j) {
                float3 dl = direct_sample(sc,m,s.p,po,n,s.ng,wo,probs,rng,j);
                L += limit_energy(beta*dl,bounce >= 1 ? cfg.params.y : 0.0f);
            }

            float r = rng.f();
            float2 u = rng.pair();
            float3 wi;
            if (r < probs.x) {
                blur = 0.6f;
                wi = cosine_sample(n,u.x,u.y);
            } else {
                wi = sample_specular(m,n,wo,r>=probs.x+probs.y,u.x,u.y);
            }
            if (dot(wi,s.ng) <= 0.0f) break;
            pdf = pdf_opaque(m,n,wo,wi,probs);
            if (pdf <= 1e-12f) break;
            beta *= eval_opaque(m,n,wo,wi) / pdf;
            opaque = true;
            o = po;
            d = wi;
            if (++bounce > 3) {
                float q = clamp(max3(beta),0.05f,0.95f);
                if (rng.f() > q) break;
                beta /= q;
            }
            beta = limit_energy(beta,20.0f);
        }
        if (!queued) break;
        Branch branch = pending[--queued];
        o = branch.origin;
        d = branch.direction;
        beta = branch.weight;
        extinction = branch.extinction;
        bounce = branch.bounce;
        pdf = blur = 0.0f;
        opaque = guide = false;
    }
    return L;
}

kernel void trace_pixels(constant Config &cfg [[buffer(0)]],
                         const device float4 *vertices [[buffer(1)]],
                         const device Attr *attrs [[buffer(2)]],
                         const device float4 *edges [[buffer(3)]],
                         const device RawMat *materials [[buffer(4)]],
                         const device Light *lights [[buffer(5)]],
                         const device Emitter *emitters [[buffer(6)]],
                         const device ImageInfo *info [[buffer(7)]],
                         const device float4 *pixels [[buffer(8)]],
                         primitive_acceleration_structure geometry [[buffer(9)]],
                         device Output *outputs [[buffer(10)]],
                         constant uint4 &job [[buffer(11)]],
                         uint2 tid [[thread_position_in_grid]]) {
    uint2 xy = tid + job.zw;
    if (any(xy >= cfg.frame.xy)) return;
    uint id = xy.y * cfg.frame.x + xy.x;
    Scene sc = {&cfg,vertices,attrs,edges,materials,lights,emitters,info,pixels,geometry};
    Output sum = {};
    if (job.x != 0u) sum = outputs[id];
    Rng rng;
    rng.init(cfg.options.xy,id,job.x,as_type<uint2>(float2(sum.albedo.w,sum.normal.w)));
    float aspect = float(cfg.frame.x)/float(cfg.frame.y);
    for (uint s = job.x; s < job.x + job.y; ++s) {
        rng.start(s);
        float2 uv = (float2(xy)+rng.pair()) / float2(cfg.frame.xy) * 2.0f - 1.0f;
        float3 delta = cfg.right.xyz * (uv.x*aspect) - cfg.up.xyz * uv.y;
        float3 o = cfg.pos.xyz;
        float3 d = cfg.forward.xyz;
        if (cfg.forward.w > 0.0f) {
            o += delta * cfg.forward.w;
        } else {
            d = unit(d + delta * cfg.pos.w);
            if (cfg.right.w > 0.0f) {
                float3 focus = o + d * (cfg.up.w / dot(d,cfg.forward.xyz));
                float radius = cfg.right.w * 0.5f * sqrt(rng.f());
                float angle = 2.0f * PI * rng.f();
                o += radius * (cfg.right.xyz*cos(angle) + cfg.up.xyz*sin(angle));
                d = unit(focus - o);
            }
        }
        float3 albedo = 0.0f, normal = 0.0f;
        float3 c = trace_path(sc,o,d,rng,albedo,normal);
        if (!all(isfinite(c))) c = 0.0f;
        float y = lum(c);
        sum.color += float4(c,y*y);
        sum.albedo.xyz += albedo;
        sum.normal.xyz += normal;
    }
    sum.albedo.w = as_type<float>(uint(rng.state));
    sum.normal.w = as_type<float>(uint(rng.state >> 32));
    outputs[id] = sum;
}
