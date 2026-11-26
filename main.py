"""3D boids on wgpu-py.

GPU compute simulation (spatial hash, toroidal world, obstacle avoidance,
leader) + instanced rendering with an FPS/TPS HUD. Simulation is capped at
60 ticks/second via a fixed-timestep accumulator.

Run:  python main.py --boids 1000000
"""

import argparse
import math
import time

import numpy as np
import wgpu
from rendercanvas.auto import RenderCanvas, loop

from shaders import BOID_WGSL, LINE_WGSL, OVERLAY_WGSL
from text import build_atlas, build_text_quads
from world import World

TICK_HZ = 60
TICK_DT = 1.0 / TICK_HZ
MAX_CATCHUP_STEPS = 4
MAX_CHARS = 128


def perspective(fovy, aspect, near, far):
    f = 1.0 / math.tan(fovy / 2.0)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / aspect
    m[1, 1] = f
    m[2, 2] = (far + near) / (near - far)
    m[2, 3] = 2.0 * far * near / (near - far)
    m[3, 2] = -1.0
    return m


def look_at(eye, target, up):
    eye, target, up = map(lambda v: np.asarray(v, dtype=np.float64), (eye, target, up))
    f = target - eye
    f /= max(np.linalg.norm(f), 1e-9)
    r = np.cross(f, up)
    r /= max(np.linalg.norm(r), 1e-9)
    u = np.cross(r, f)
    m = np.eye(4, dtype=np.float32)
    m[0, :3], m[1, :3], m[2, :3] = r, u, -f
    m[:3, 3] = -r @ eye, -u @ eye, f @ eye
    return m


def build_tetra():
    """Tetrahedron pointing +Z: 4 faces, 12 vertices (pos, normal)."""
    nose = np.array([0.0, 0.0, 1.6])
    tail = np.array([
        [0.0, 0.9, -0.55],
        [-0.78, -0.45, -0.55],
        [0.78, -0.45, -0.55],
    ])
    center = np.array([0.0, 0.0, 0.1])
    faces = [(0, 1, 2), (0, 2, 3), (0, 3, 1), (1, 3, 2)]
    verts = []
    for a, b, c in faces:
        tri = [nose if i == 0 else tail[i - 1] for i in (a, b, c)]
        n = np.cross(tri[1] - tri[0], tri[2] - tri[0])
        if np.dot(n, np.mean(tri, axis=0) - center) < 0:
            n = -n
            tri = tri[::-1]
        n /= max(np.linalg.norm(n), 1e-9)
        for p in tri:
            verts.extend([*p, *n])
    return np.asarray(verts, dtype=np.float32)


def build_lines(world):
    """Line-list vertices (pos, color) for world bounds and obstacle rings."""
    s = world.world_size
    c = np.array([0.35, 0.45, 0.60, 0.35], dtype=np.float32)
    co = np.array([0.90, 0.35, 0.25, 0.45], dtype=np.float32)
    corners = np.array([[x, y, z] for x in (0, s) for y in (0, s) for z in (0, s)],
                       dtype=np.float32)
    edges = [(0, 1), (2, 3), (4, 5), (6, 7), (0, 2), (1, 3), (4, 6), (5, 7),
             (0, 4), (1, 5), (2, 6), (3, 7)]
    verts = []
    for a, b in edges:
        for p in (corners[a], corners[b]):
            verts.append([*p, *c])
    seg = 48
    for (ox, oy, oz, r) in world.obstacles:
        for axis in range(3):
            for i in range(seg):
                for t in (i / seg, (i + 1) / seg):
                    a = t * 2 * math.pi
                    p = [ox, oy, oz]
                    p[(axis + 1) % 3] += r * math.cos(a)
                    p[(axis + 2) % 3] += r * math.sin(a)
                    verts.append([*p, *co])
    return np.asarray(verts, dtype=np.float32).ravel()


class App:
    def __init__(self, canvas, args):
        self.canvas = canvas
        self.paused = False

        try:
            adapter = wgpu.gpu.request_adapter_sync(
                power_preference="high-performance")
            self.device = adapter.request_device_sync()
        except Exception as exc:
            raise SystemExit(
                "No wgpu adapter available. A Vulkan/Metal/DX12 GPU (or "
                "software driver such as lavapipe) is required. "
                f"Underlying error: {exc}")
        self.ctx = canvas.get_context("wgpu")
        self.tex_format = self.ctx.get_preferred_format(adapter)
        self.ctx.configure(device=self.device, format=self.tex_format)

        self.world = World(self.device, n=args.boids, world_size=args.world,
                           perception=args.perception, seed=args.seed,
                           obstacle_count=args.obstacles)

        self._build_render()
        self._build_overlay()

        self.cam_yaw, self.cam_pitch = 0.7, 0.5
        self.cam_dist = args.world * 1.9
        self.cam_target = np.array([args.world * 0.5] * 3, dtype=np.float64)
        self._drag_last = None

        self._last_t = time.perf_counter()
        self._acc = 0.0
        self._win_start = self._last_t
        self._frames = 0
        self._tps_count = 0
        self.fps, self.tps = 0.0, 0.0

        self._depth_tex = None
        self._size = (0, 0)

        canvas.add_event_handler(self.on_event, "pointer_down", "pointer_move",
                                 "pointer_up", "wheel", "key_down")

    # ---------- setup ----------

    def _build_render(self):
        device = self.device
        st = wgpu.ShaderStage
        u = wgpu.BufferUsage

        self.cam_buf = device.create_buffer(size=96, usage=u.UNIFORM | u.COPY_DST)

        tetra = build_tetra()
        self.tetra_buf = device.create_buffer(size=tetra.nbytes,
                                              usage=u.VERTEX | u.COPY_DST)
        device.queue.write_buffer(self.tetra_buf, 0, tetra.tobytes())

        lines = build_lines(self.world)
        self.lines_buf = device.create_buffer(size=lines.nbytes,
                                              usage=u.VERTEX | u.COPY_DST)
        device.queue.write_buffer(self.lines_buf, 0, lines.tobytes())
        self.line_count = len(lines) // 7

        sm_boid = device.create_shader_module(code=BOID_WGSL)
        sm_line = device.create_shader_module(code=LINE_WGSL)

        cam_bgl = device.create_bind_group_layout(entries=[
            dict(binding=0, visibility=st.VERTEX | st.FRAGMENT,
                 buffer=dict(type="uniform")),
            dict(binding=1, visibility=st.VERTEX,
                 buffer=dict(type="read-only-storage")),
            dict(binding=2, visibility=st.VERTEX,
                 buffer=dict(type="read-only-storage")),
        ])
        self.cam_playout = device.create_pipeline_layout(
            bind_group_layouts=[cam_bgl])

        pos_buf, vel_buf = self.world.current_buffers

        def res(buf):
            return dict(buffer=buf, offset=0, size=buf.size)

        def make_cam_bg(pos_buf, vel_buf):
            return device.create_bind_group(layout=cam_bgl, entries=[
                dict(binding=0, resource=res(self.cam_buf)),
                dict(binding=1, resource=res(pos_buf)),
                dict(binding=2, resource=res(vel_buf)),
            ])

        self.cam_bgs = [
            make_cam_bg(self.world.pos[0], self.world.vel[0]),
            make_cam_bg(self.world.pos[1], self.world.vel[1]),
        ]

        self.boid_pipe = device.create_render_pipeline(
            layout=self.cam_playout,
            vertex=dict(module=sm_boid, entry_point="vs_main", buffers=[{
                "array_stride": 24, "step_mode": "vertex",
                "attributes": [
                    dict(shader_location=0, offset=0, format="float32x3"),
                    dict(shader_location=1, offset=12, format="float32x3"),
                ]}]),
            primitive=dict(topology="triangle-list", cull_mode="back"),
            depth_stencil=dict(format="depth24plus", depth_write_enabled=True,
                               depth_compare="less"),
            fragment=dict(module=sm_boid, entry_point="fs_main",
                          targets=[dict(format=self.tex_format)]))

        line_bgl = device.create_bind_group_layout(entries=[
            dict(binding=0, visibility=st.VERTEX | st.FRAGMENT,
                 buffer=dict(type="uniform"))])
        self.line_playout = device.create_pipeline_layout(
            bind_group_layouts=[line_bgl])
        self.line_bg = device.create_bind_group(layout=line_bgl, entries=[
            dict(binding=0, resource=res(self.cam_buf))])
        self.line_pipe = device.create_render_pipeline(
            layout=self.line_playout,
            vertex=dict(module=sm_line, entry_point="vs_main", buffers=[{
                "array_stride": 28, "step_mode": "vertex",
                "attributes": [
                    dict(shader_location=0, offset=0, format="float32x3"),
                    dict(shader_location=1, offset=12, format="float32x4"),
                ]}]),
            primitive=dict(topology="line-list"),
            depth_stencil=dict(format="depth24plus", depth_write_enabled=True,
                               depth_compare="less"),
            fragment=dict(module=sm_line, entry_point="fs_main",
                          targets=[dict(format=self.tex_format)]))

    def _build_overlay(self):
        device = self.device
        st = wgpu.ShaderStage
        u = wgpu.BufferUsage

        data, w, h = build_atlas()
        tex = device.create_texture(size=(w, h, 1), format="rgba8unorm",
                                    usage=wgpu.TextureUsage.TEXTURE_BINDING |
                                    wgpu.TextureUsage.COPY_DST)
        device.queue.write_texture(
            dict(texture=tex, mip_level=0, origin=(0, 0, 0)), data,
            dict(offset=0, bytes_per_row=w * 4, rows_per_image=h), (w, h, 1))
        self.font_view = tex.create_view()
        self.font_sampler = device.create_sampler(mag_filter="nearest",
                                                  min_filter="nearest")

        self.overlay_vbuf = device.create_buffer(size=MAX_CHARS * 6 * 16,
                                                 usage=u.VERTEX | u.COPY_DST)
        self.overlay_ubufs = [device.create_buffer(size=32, usage=u.UNIFORM | u.COPY_DST)
                              for _ in range(2)]

        sm = device.create_shader_module(code=OVERLAY_WGSL)
        bgl = device.create_bind_group_layout(entries=[
            dict(binding=0, visibility=st.VERTEX | st.FRAGMENT,
                 buffer=dict(type="uniform")),
            dict(binding=1, visibility=st.FRAGMENT, sampler=dict(type="filtering")),
            dict(binding=2, visibility=st.FRAGMENT,
                 texture=dict(sample_type="float", view_dimension="2d")),
        ])
        playout = device.create_pipeline_layout(bind_group_layouts=[bgl])

        def res(buf):
            return dict(buffer=buf, offset=0, size=buf.size)

        self.overlay_bgs = [
            device.create_bind_group(layout=bgl, entries=[
                dict(binding=0, resource=res(self.overlay_ubufs[i])),
                dict(binding=1, resource=self.font_sampler),
                dict(binding=2, resource=self.font_view),
            ]) for i in range(2)
        ]
        self.overlay_pipe = device.create_render_pipeline(
            layout=playout,
                        vertex=dict(module=sm, entry_point="vs_main", buffers=[{
                "array_stride": 16, "step_mode": "vertex",
                "attributes": [
                    dict(shader_location=0, offset=0, format="float32x2"),
                    dict(shader_location=1, offset=8, format="float32x2"),
                ]}]),
            primitive=dict(topology="triangle-list"),
            depth_stencil=dict(format="depth24plus", depth_write_enabled=False,
                               depth_compare="always"),
            fragment=dict(module=sm, entry_point="fs_main", targets=[dict(
                format=self.tex_format,
                blend=dict(color=dict(src_factor="src-alpha",
                                      dst_factor="one-minus-src-alpha",
                                      operation="add"),
                           alpha=dict(src_factor="one",
                                      dst_factor="one-minus-src-alpha",
                                      operation="add")))]))

    # ---------- interaction ----------

    def on_event(self, ev):
        etype = ev["event_type"]
        if etype == "pointer_down":
            if 1 in tuple(ev.get("buttons") or ()):
                self._drag_last = (ev["x"], ev["y"])
        elif etype == "pointer_move":
            if self._drag_last is not None:
                x, y = ev["x"], ev["y"]
                self.cam_yaw += (x - self._drag_last[0]) * 0.005
                self.cam_pitch = max(-1.5, min(1.5,
                                     self.cam_pitch + (y - self._drag_last[1]) * 0.005))
                self._drag_last = (x, y)
        elif etype == "pointer_up":
            self._drag_last = None
        elif etype == "wheel":
            self.cam_dist *= math.exp(ev["dy"] * 0.0015)
            self.cam_dist = max(self.world.world_size * 0.05,
                                min(self.cam_dist, self.world.world_size * 6.0))
        elif etype == "key_down":
            key = ev.get("key", "")
            if key in (" ", "Space"):
                self.paused = not self.paused
            elif key in ("r", "R"):
                self.world.reset()
            elif key == "Escape":
                self.canvas.close()

    # ---------- frame ----------

    def draw_frame(self):
        now = time.perf_counter()
        dt = min(now - self._last_t, 0.25)
        self._last_t = now
        self._frames += 1

        elapsed = now - self._win_start
        if elapsed >= 0.5:
            self.fps = self._frames / elapsed
            self.tps = self._tps_count / elapsed
            self._frames = 0
            self._tps_count = 0
            self._win_start = now

        if not self.paused:
            self._acc += dt
            steps = 0
            while self._acc >= TICK_DT and steps < MAX_CATCHUP_STEPS:
                self.world.step()
                self._acc -= TICK_DT
                steps += 1
                self._tps_count += 1
            if self._acc > TICK_DT:
                self._acc = 0.0

        self._render()

    def _render(self):
        device = self.device
        size = self.canvas.get_physical_size()
        if size != self._size:
            self._size = size
            self.ctx.configure(device=device, format=self.tex_format)
            if self._depth_tex is not None:
                self._depth_tex.destroy()
            self._depth_tex = device.create_texture(
                size=(size[0], size[1], 1), format="depth24plus",
                usage=wgpu.TextureUsage.RENDER_ATTACHMENT)
            self._depth_view = self._depth_tex.create_view()

        self._update_camera(size)

        pos_buf, vel_buf = self.world.current_buffers
        cam_bg = self.cam_bgs[self.world.phase]

        encoder = device.create_command_encoder()
        rp = encoder.begin_render_pass(
            color_attachments=[dict(view=self.ctx.get_current_texture().create_view(),
                                    clear_value=(0.02, 0.03, 0.06, 1.0),
                                    load_op="clear", store_op="store")],
            depth_stencil_attachment=dict(view=self._depth_view,
                                          depth_clear_value=1.0,
                                          depth_load_op="clear",
                                          depth_store_op="store"))

        n = self.world.n
        rp.set_pipeline(self.boid_pipe)
        rp.set_bind_group(0, cam_bg)
        rp.set_vertex_buffer(0, self.tetra_buf)
        rp.draw(12, n)

        rp.set_pipeline(self.line_pipe)
        rp.set_bind_group(0, self.line_bg)
        rp.set_vertex_buffer(0, self.lines_buf)
        rp.draw(self.line_count)

        self._draw_overlay(rp, size)
        rp.end()
        device.queue.submit([encoder.finish()])

    def _update_camera(self, size):
        w, h = max(size[0], 1), max(size[1], 1)
        eye = self.cam_target + self.cam_dist * np.array([
            math.cos(self.cam_pitch) * math.sin(self.cam_yaw),
            math.sin(self.cam_pitch),
            math.cos(self.cam_pitch) * math.cos(self.cam_yaw),
        ])
        view = look_at(eye, self.cam_target, (0.0, 1.0, 0.0))
        proj = perspective(math.radians(60.0), w / h, 1.0,
                           self.world.world_size * 8.0)
        vp = (proj @ view).astype(np.float32)
        misc = (1.4,
                self.world.world_size * 1.2,
                self.world.world_size * 3.5,
                self.world.max_speed)
        data = vp.T.tobytes() + np.asarray(
            [*eye, 0.0, *misc], dtype="<f4").tobytes()
        self.device.queue.write_buffer(self.cam_buf, 0, data)

    def _draw_overlay(self, rp, size):
        w, h = max(size[0], 1), max(size[1], 1)
        scale = 2.0
        line1 = f"FPS {self.fps:5.1f}   TPS {self.tps:3.0f}/60   BOIDS {self.world.n}"[:MAX_CHARS]
        line2 = ("DRAG ROTATE   WHEEL ZOOM   SPACE PAUSE" +
                 ("   PAUSED" if self.paused else ""))[:MAX_CHARS]
        tps_color = (0.4, 1.0, 0.5, 1.0) if self.tps >= 55.0 else \
                    (1.0, 0.6, 0.2, 1.0)

        arr1, count1 = build_text_quads(line1, 14, 14, scale)
        arr2, count2 = build_text_quads(line2, 14, 14 + 9 * scale, scale)
        if count1 + count2 > MAX_CHARS * 6:
            return
        q = self.device.queue
        q.write_buffer(self.overlay_vbuf, 0, arr1.tobytes())
        q.write_buffer(self.overlay_vbuf, arr1.nbytes, arr2.tobytes())
        q.write_buffer(self.overlay_ubufs[0], 0,
                       np.asarray([w, h, 0, 0, 0.9, 0.95, 1.0, 1.0],
                                  dtype="<f4").tobytes())
        q.write_buffer(self.overlay_ubufs[1], 0,
                       np.asarray([w, h, 0, 0, *tps_color], dtype="<f4").tobytes())

        rp.set_pipeline(self.overlay_pipe)
        rp.set_bind_group(0, self.overlay_bgs[0])
        rp.set_vertex_buffer(0, self.overlay_vbuf)
        rp.draw(count1)
        rp.set_bind_group(0, self.overlay_bgs[1])
        rp.draw(count2, 1, count1, 0)


def main():
    parser = argparse.ArgumentParser(description="3D boids on wgpu")
    parser.add_argument("--boids", type=int, default=1_000,
                        help="number of boids (default 1000)")
    parser.add_argument("--world", type=float, default=128.0,
                        help="world cube edge length (default 128)")
    parser.add_argument("--perception", type=float, default=8.0,
                        help="perception radius (default 8)")
    parser.add_argument("--obstacles", type=int, default=6,
                        help="number of obstacle spheres (default 6)")
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    canvas = RenderCanvas(size=(1600, 900), title="Boids 3D (wgpu)",
                          update_mode="continuous", vsync=True, max_fps=240)
    app = App(canvas, args)
    canvas.request_draw(app.draw_frame)
    loop.run()


if __name__ == "__main__":
    main()
