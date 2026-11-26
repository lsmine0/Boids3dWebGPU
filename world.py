"""GPU-resident boids world (wgpu compute).

All state lives in storage buffers; the CPU never reads boid data back.
Each tick runs three compute passes:
  1. clear_grid  - reset spatial-hash heads
  2. insert      - build per-cell linked lists (O(n))
  3. update      - flocking + avoidance + leader, ping-pong into next buffers

Positions wrap on a torus; neighbor distances use the shortest wrapped
path so flocks cross world borders seamlessly.
"""

import math
import struct

import numpy as np
import wgpu

from shaders import SIM_WGSL


class World:
    def __init__(self, device, n=1_000_000, world_size=512.0, perception=8.0,
                 sep_radius=3.0, obstacle_count=6, seed=7):
        self.device = device
        self.n = int(n)
        self.world_size = float(world_size)
        self.tick = 0
        self.phase = 0

        cell_size = perception
        grid_dim = max(1, int(math.ceil(world_size / cell_size)))
        if grid_dim > 128:
            grid_dim = 128
            cell_size = world_size / grid_dim
        self.grid_dim = grid_dim
        num_cells = self.grid_dim ** 3

        self.max_speed = 2.0
        self.min_speed = 0.6
        fov_half_deg = 120.0
        fov_cos = math.cos(math.radians(fov_half_deg))
        leader_radius = min(world_size * 0.25, 120.0)

        self.params_dtype = np.dtype([
            ("n", "<u4"), ("grid_dim", "<u4"), ("tick", "<u4"), ("obstacle_count", "<u4"),
            ("world", "<f4", 4),      # size, cell, d2, sep2
            ("weights", "<f4", 4),    # align, cohere, sep, jitter
            ("limits", "<f4", 4),     # max_speed, min_speed, fov_cos, leader_radius
            ("avoid_p", "<f4", 4),    # avoid_strength, slide, avoid_margin, -
        ])
        params = np.zeros((), dtype=self.params_dtype)
        params["n"] = self.n
        params["grid_dim"] = self.grid_dim
        params["tick"] = 0
        params["obstacle_count"] = obstacle_count
        params["world"] = (world_size, cell_size, perception ** 2, sep_radius ** 2)
        params["weights"] = (0.05, 0.02, 0.40, 0.04)
        params["limits"] = (self.max_speed, self.min_speed, fov_cos, 0.0)
        params["avoid_p"] = (1.5, 0.6, 6.0, 0.0)

        queue = device.queue
        u = wgpu.BufferUsage
        self.params_buf = device.create_buffer(size=self.params_dtype.itemsize,
                                               usage=u.UNIFORM | u.COPY_DST)
        queue.write_buffer(self.params_buf, 0, params.tobytes())

        rng = np.random.default_rng(seed)
        self.obstacles = self._make_obstacles(rng, obstacle_count)
        ob_data = np.array(self.obstacles, dtype="<f4")
        self.obstacles_buf = device.create_buffer(size=ob_data.nbytes,
                                                  usage=u.STORAGE | u.COPY_DST)
        queue.write_buffer(self.obstacles_buf, 0, ob_data.tobytes())

        vec4_bytes = self.n * 16
        self.pos = [self._buf(vec4_bytes), self._buf(vec4_bytes)]
        self.vel = [self._buf(vec4_bytes), self._buf(vec4_bytes)]
        self.heads_buf = device.create_buffer(size=num_cells * 4, usage=u.STORAGE)
        self.nexts_buf = self._buf(self.n * 4)

        self._build_pipelines()
        self._write_tick()

    def _buf(self, size):
        return self.device.create_buffer(
            size=size,
            usage=wgpu.BufferUsage.STORAGE | wgpu.BufferUsage.COPY_DST)

    def _make_obstacles(self, rng, count):
        s = self.world_size
        obs = []
        for i in range(count):
            ang = i / max(count, 1) * 2 * math.pi
            cx = s * (0.5 + 0.28 * math.cos(ang * 1.7 + 0.5))
            cy = s * (0.5 + 0.28 * math.sin(ang * 1.3 + 1.9))
            cz = s * (0.5 + 0.28 * math.cos(ang * 2.1 + 3.7))
            r = s * rng.uniform(0.03, 0.06)
            obs.append((cx, cy, cz, r))
        return obs

    def _build_pipelines(self):
        device = self.device
        st = wgpu.ShaderStage
        module = device.create_shader_module(code=SIM_WGSL)

        entries = [
            dict(binding=0, visibility=st.COMPUTE,
                 buffer=dict(type="uniform")),
            dict(binding=1, visibility=st.COMPUTE,
                 buffer=dict(type="read-only-storage")),
            dict(binding=2, visibility=st.COMPUTE,
                 buffer=dict(type="read-only-storage")),
            dict(binding=3, visibility=st.COMPUTE,
                 buffer=dict(type="storage")),
            dict(binding=4, visibility=st.COMPUTE,
                 buffer=dict(type="storage")),
            dict(binding=5, visibility=st.COMPUTE,
                 buffer=dict(type="storage")),
            dict(binding=6, visibility=st.COMPUTE,
                 buffer=dict(type="storage")),
            dict(binding=7, visibility=st.COMPUTE,
                 buffer=dict(type="read-only-storage")),
        ]
        bgl = device.create_bind_group_layout(entries=entries)
        playout = device.create_pipeline_layout(bind_group_layouts=[bgl])

        def res(buf):
            return dict(buffer=buf, offset=0, size=buf.size)

        def make_bg(pos_in, vel_in, pos_out, vel_out):
            entries = [
                dict(binding=0, resource=res(self.params_buf)),
                dict(binding=1, resource=res(pos_in)),
                dict(binding=2, resource=res(vel_in)),
                dict(binding=3, resource=res(pos_out)),
                dict(binding=4, resource=res(vel_out)),
                dict(binding=5, resource=res(self.heads_buf)),
                dict(binding=6, resource=res(self.nexts_buf)),
                dict(binding=7, resource=res(self.obstacles_buf)),
            ]
            return device.create_bind_group(layout=bgl, entries=entries)

        self.sim_bgs = [
            make_bg(self.pos[0], self.vel[0], self.pos[1], self.vel[1]),
            make_bg(self.pos[1], self.vel[1], self.pos[0], self.vel[0]),
        ]

        self.pipe_clear = device.create_compute_pipeline(
            layout=playout,
            compute=dict(module=module, entry_point="clear_grid"))
        self.pipe_insert = device.create_compute_pipeline(
            layout=playout,
            compute=dict(module=module, entry_point="grid_insert"))
        self.pipe_update = device.create_compute_pipeline(
            layout=playout,
            compute=dict(module=module, entry_point="update"))

        self.wg_clear = (self.grid_dim ** 3 + 63) // 64
        self.wg_boids = (self.n + 63) // 64

    def _write_tick(self):
        self.device.queue.write_buffer(self.params_buf, 8,
                                       struct.pack("<I", self.tick))

    def reset(self):
        queue = self.device.queue
        queue.write_buffer(self.pos[0], 0, self._initial_pos.tobytes())
        queue.write_buffer(self.pos[1], 0, self._initial_pos.tobytes())
        queue.write_buffer(self.vel[0], 0, self._initial_vel.tobytes())
        queue.write_buffer(self.vel[1], 0, self._initial_vel.tobytes())
        self.tick = 0
        self.phase = 0
        self._write_tick()

    def step(self):
        bg = self.sim_bgs[self.phase]
        encoder = self.device.create_command_encoder()

        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self.pipe_clear)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(self.wg_clear)
        cp.end()

        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self.pipe_insert)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(self.wg_boids)
        cp.end()

        cp = encoder.begin_compute_pass()
        cp.set_pipeline(self.pipe_update)
        cp.set_bind_group(0, bg)
        cp.dispatch_workgroups(self.wg_boids)
        cp.end()

        self.device.queue.submit([encoder.finish()])
        self.phase ^= 1
        self.tick += 1
        self._write_tick()

    @property
    def current_buffers(self):
        """(pos_buf, vel_buf) holding the latest state."""
        return self.pos[self.phase], self.vel[self.phase]
