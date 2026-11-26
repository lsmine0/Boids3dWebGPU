"""WGSL shaders for the 3D boids simulation.

Simulation runs fully on the GPU:
  clear_grid  - resets the spatial-hash cell heads
  insert      - builds a per-cell linked list of boids (spatial hash)
  update      - flocking rules + obstacle avoidance

The world is a torus: every distance is computed on the shortest wrapped
path, so flocking behaves identically across world borders.
"""

SIM_WGSL = """
struct Params {
    n: u32,
    grid_dim: u32,
    tick: u32,
    obstacle_count: u32,
    world: vec4<f32>,      // x: world_size, y: cell_size, z: d2, w: sep2
    weights: vec4<f32>,    // x: align, y: cohere, z: sep, w: jitter
    limits: vec4<f32>,     // x: max_speed, y: min_speed, z: fov_cos, w: leader_radius
    avoid_p: vec4<f32>,    // x: avoid_strength, y: slide, z: avoid_margin, w: unused
};

@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> pos_in: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> vel_in: array<vec4<f32>>;
@group(0) @binding(3) var<storage, read_write> pos_out: array<vec4<f32>>;
@group(0) @binding(4) var<storage, read_write> vel_out: array<vec4<f32>>;
@group(0) @binding(5) var<storage, read_write> cell_heads: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> nexts: array<u32>;
@group(0) @binding(7) var<storage, read> obstacles: array<vec4<f32>>;

const NIL: u32 = 0xFFFFFFFFu;

fn wrap_delta(a: vec3<f32>, b: vec3<f32>, s: f32) -> vec3<f32> {
    let d = b - a;
    return d - s * floor(d / s + 0.5);
}

fn hash11(x: u32) -> u32 {
    var h = x * 747796405u + 2891336453u;
    h = ((h >> ((h >> 28u) + 4u)) ^ h) * 277803737u;
    return (h >> 22u) ^ h;
}

fn rand01(x: u32) -> f32 {
    return f32(hash11(x) & 0x00FFFFFFu) / 16777216.0;
}

@compute @workgroup_size(64)
fn clear_grid(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if i >= arrayLength(&cell_heads) {
        return;
    }
    atomicStore(&cell_heads[i], NIL);
}

@compute @workgroup_size(64)
fn grid_insert(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.n {
        return;
    }
    let p = pos_in[idx].xyz;
    let cs = params.world.y;
    let g = i32(params.grid_dim);
    var c = vec3<i32>(floor(p / cs));
    c = ((c % g) + g) % g;
    let cell = u32(c.x + g * (c.y + g * c.z));
    let old = atomicExchange(&cell_heads[cell], idx);
    nexts[idx] = old;
}

@compute @workgroup_size(64)
fn update(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if idx >= params.n {
        return;
    }

    let s = params.world.x;
    let cs = params.world.y;
    let g = i32(params.grid_dim);
    let d2 = params.world.z;
    let sep2 = params.world.w;
    let w = params.weights;
    let lim = params.limits;

    let p = pos_in[idx].xyz;
    let v = vel_in[idx].xyz;

    var align_v = vec3<f32>(0.0);
    var cohere_v = vec3<f32>(0.0);
    var sep_v = vec3<f32>(0.0);
    var count = 0u;

    var c = vec3<i32>(floor(p / cs));
    c = ((c % g) + g) % g;

    let fwd = select(vec3<f32>(0.0, 0.0, 1.0), normalize(v), dot(v, v) > 1e-8);

    for (var dz = -1; dz <= 1; dz += 1) {
        for (var dy = -1; dy <= 1; dy += 1) {
            for (var dx = -1; dx <= 1; dx += 1) {
                let cc = (c + vec3<i32>(dx, dy, dz) + g) % g;
                let cell = u32(cc.x + g * (cc.y + g * cc.z));
                var j = atomicLoad(&cell_heads[cell]);
                var iters = 0u;
                loop {
                    if j == NIL || iters >= 96u {
                        break;
                    }
                    iters += 1u;
                    if j != idx {
                        let op = pos_in[j].xyz;
                        let dv = wrap_delta(p, op, s);
                        let dist2 = dot(dv, dv);
                        if dist2 < d2 && dist2 > 1e-6 {
                            let dist = sqrt(dist2);
                            let dir = dv / dist;
                            if dot(fwd, dir) > lim.z {
                                count += 1u;
                                align_v += vel_in[j].xyz;
                                cohere_v += dv;
                            }
                            if dist2 < sep2 {
                                sep_v -= dir * (1.0 - dist / sqrt(sep2));
                            }
                        }
                    }
                    j = nexts[j];
                }
            }
        }
    }

    var force = vec3<f32>(0.0);
    if count > 0u {
        let fc = f32(count);
        force += w.x * (align_v / fc - v);
        force += w.y * (cohere_v / fc);
    }
    force += w.z * sep_v;

    for (var i = 0u; i < params.obstacle_count; i += 1u) {
        let ob = obstacles[i];
        let dv = wrap_delta(ob.xyz, p, s);
        let dist = length(dv);
        let influence = ob.w + params.avoid_p.z;
        if dist < influence && dist > 1e-4 {
            let strength = 1.0 - dist / influence;
            let radial = dv / dist;
            force += radial * params.avoid_p.x * strength * strength;
            let tang = v - radial * dot(v, radial);
            let tang2 = dot(tang, tang);
            if tang2 > 1e-6 {
                force += (tang * inverseSqrt(tang2)) * params.avoid_p.y * strength;
            }
        }
    }

    let rbase = hash11(idx * 3u + params.tick * 9781u);
    let jx = rand01(rbase) - 0.5;
    let jy = rand01(rbase ^ 0x9E3779B9u) - 0.5;
    let jz = rand01(rbase ^ 0x85EBCA6Bu) - 0.5;
    force += vec3<f32>(jx, jy, jz) * w.w;

    var nv = v + force;
    let sp = length(nv);
    if sp > lim.x {
        nv = nv * (lim.x / sp);
    } else if sp < lim.y {
        nv = nv * (lim.y / max(sp, 1e-6));
    }

    var np = p + nv;

    for (var i = 0u; i < params.obstacle_count; i += 1u) {
        let ob = obstacles[i];
        let dv = wrap_delta(ob.xyz, np, s);
        let dist = length(dv);
        if dist < ob.w + params.avoid_p.z {
            let radial = select(vec3<f32>(0.0, 0.0, 1.0), dv / dist, dist > 1e-4);
            let vin = dot(nv, radial);
            if vin < 0.0 {
                nv = nv - radial * vin;
            }
            if dist < ob.w + 0.2 {
                np = ob.xyz + radial * (ob.w + 0.2);
            }
        }
    }

    np = np - s * floor(np / s);

    pos_out[idx] = vec4<f32>(np, 0.0);
    vel_out[idx] = vec4<f32>(nv, 0.0);
}
"""

BOID_WGSL = """
struct Cam {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    misc: vec4<f32>,  // x: boid scale, y: fog start, z: fog end, w: max speed
};

@group(0) @binding(0) var<uniform> cam: Cam;
@group(0) @binding(1) var<storage, read> positions: array<vec4<f32>>;
@group(0) @binding(2) var<storage, read> velocities: array<vec4<f32>>;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) normal: vec3<f32>,
    @location(1) color: vec3<f32>,
    @location(2) view_depth: f32,
};

@vertex
fn vs_main(@location(0) corner: vec3<f32>, @location(1) normal: vec3<f32>,
           @builtin(instance_index) ii: u32) -> VSOut {
    let pd = positions[ii];
    let v = velocities[ii].xyz;
    let p = pd.xyz;

    var f = v;
    if dot(f, f) < 1e-8 {
        f = vec3<f32>(0.0, 0.0, 1.0);
    } else {
        f = normalize(f);
    }
    var up0 = vec3<f32>(0.0, 1.0, 0.0);
    if abs(f.y) > 0.99 {
        up0 = vec3<f32>(1.0, 0.0, 0.0);
    }
    let r = normalize(cross(up0, f));
    let u = cross(f, r);

    let sc = cam.misc.x;
    let wp = p + r * (corner.x * sc) + u * (corner.y * sc) + f * (corner.z * sc);

    var out: VSOut;
    out.pos = cam.view_proj * vec4<f32>(wp, 1.0);
    out.normal = normalize(r * normal.x + u * normal.y + f * normal.z);

    let t = clamp(length(v) / max(cam.misc.w, 0.001), 0.0, 1.0);
    let cold = vec3<f32>(0.16, 0.42, 0.95);
    let warm = vec3<f32>(0.55, 0.95, 1.0);
    var col = mix(cold, warm, t);
    out.color = col;
    out.view_depth = length(wp - cam.cam_pos.xyz);
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let l = normalize(vec3<f32>(0.5, 0.8, 0.3));
    let lam = abs(dot(in.normal, l)) * 0.75 + 0.25;
    let fog = clamp((in.view_depth - cam.misc.y) / (cam.misc.z - cam.misc.y), 0.0, 1.0);
    let bg = vec3<f32>(0.02, 0.03, 0.06);
    let col = mix(in.color * lam, bg, fog);
    return vec4<f32>(col, 1.0);
}
"""

LINE_WGSL = """
struct Cam {
    view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,
    misc: vec4<f32>,
};

@group(0) @binding(0) var<uniform> cam: Cam;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) color: vec4<f32>,
};

@vertex
fn vs_main(@location(0) p: vec3<f32>, @location(1) col: vec4<f32>) -> VSOut {
    var out: VSOut;
    out.pos = cam.view_proj * vec4<f32>(p, 1.0);
    out.color = col;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    return in.color;
}
"""

OVERLAY_WGSL = """
struct OverlayU {
    size: vec4<f32>,   // x: width, y: height, z,w unused
    color: vec4<f32>,
};

@group(0) @binding(0) var<uniform> u: OverlayU;
@group(0) @binding(1) var s: sampler;
@group(0) @binding(2) var t: texture_2d<f32>;

struct VSOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@location(0) px: vec2<f32>, @location(1) uv: vec2<f32>) -> VSOut {
    var out: VSOut;
    let ndc = vec2<f32>(px.x / u.size.x * 2.0 - 1.0, 1.0 - px.y / u.size.y * 2.0);
    out.pos = vec4<f32>(ndc, 0.0, 1.0);
    out.uv = uv;
    return out;
}

@fragment
fn fs_main(in: VSOut) -> @location(0) vec4<f32> {
    let a = textureSample(t, s, in.uv).a;
    return vec4<f32>(u.color.rgb, a * u.color.a);
}
"""
