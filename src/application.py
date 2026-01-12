from threading import Semaphore
import time
import numpy as np

from .simple_trainer import Runner, Config
from .splats import Splats
from .camera import CameraController, CameraState
from .memory.buffer import Buffer
from .network.network import NetworkEntity
from .constants import BUFFER_MEMORY_SIZE, OCTREE_NODE_MAX_GS, USE_COMPRESSED_SPLATS

import OpenGL.GL as gl
import OpenGL.GLUT as glut

import os
try:
    del os.environ['DISPLAY']
except:
    pass

class Application:
    def __init__(self, width: int, height: int, buffer: Buffer, use_compressed_splats: bool) -> None:
        self.width = width
        self.height = height
        self.camera_controller = CameraController(fov = self.width / self.height)

        # Memory management
        self.buffer = buffer
        self.semaphore = Semaphore()
        self.buffer_allocation_tasks = []
        self.client_memory_slots: dict = {}
        
        # Rasterization
        self.runner = Runner(0, 0, 1, Config())
        self.runner.splats = self.buffer.get_raw_buffer()

        # Inputs management
        self.last_mouse_x = 0
        self.last_mouse_y = 0
        self.dx = 0
        self.dy = 0
        self.keys_pressed = set()  # Track currently pressed keys

        # Network
        self.client = NetworkEntity()
        self.client.register_listener("splats", self.on_splats_received)

        time.sleep(5)
        if use_compressed_splats:
            self.client.start_compressed_splats_listener()
        else:
            self.client.start_splats_listener()

        self.last_time = 0

        self.last_camera = CameraState(1.0, 1.0, np.eye(4))
        self.frame = 0
        self.send_camera_every = 25

    def init_opengl(self):
        glut.glutInit()
        glut.glutInitDisplayMode(glut.GLUT_DOUBLE | glut.GLUT_RGB)
        glut.glutCreateWindow(b"FRAGS Client")
        glut.glutReshapeWindow(self.width, self.height)

        glut.glutSetOption(glut.GLUT_ACTION_ON_WINDOW_CLOSE, 2)

        # Register callbacks
        glut.glutDisplayFunc(self.render)
        glut.glutKeyboardFunc(self.on_key_press)
        glut.glutKeyboardUpFunc(self.on_key_release)
        glut.glutMotionFunc(self.on_mouse_motion)  # Track mouse motion while buttons are pressed
        glut.glutPassiveMotionFunc(self.on_mouse_motion)  # Track mouse motion without buttons pressed
        glut.glutEntryFunc(self.on_window_focus)  # Track window focus

        glut.glutCloseFunc(self.on_close)

        # Create texture
        self.texture_id = gl.glGenTextures(1)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture_id)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MIN_FILTER, gl.GL_LINEAR)
        gl.glTexParameteri(gl.GL_TEXTURE_2D, gl.GL_TEXTURE_MAG_FILTER, gl.GL_LINEAR)

        # Hide cursor and warp to center
        self.hide_cursor()
        self.warp_cursor_to_center()

    def hide_cursor(self):
        glut.glutSetCursor(glut.GLUT_CURSOR_NONE)

    def warp_cursor_to_center(self):
        glut.glutWarpPointer(self.width // 2, self.height // 2)
        self.last_mouse_x = self.width // 2
        self.last_mouse_y = self.height // 2

    def on_window_focus(self, state):
        self.window_focused = (state == glut.GLUT_ENTERED)
        if self.window_focused:
            self.hide_cursor()
            self.warp_cursor_to_center()
        else:
            glut.glutSetCursor(glut.GLUT_CURSOR_INHERIT)  # Restore cursor when unfocused

    def on_key_press(self, key, x, y):
            self.keys_pressed.add(key)
            if key == b'\x1b':  # ESC key
                self.on_close()

    def on_key_release(self, key, x, y):
        if key in self.keys_pressed:
            self.keys_pressed.remove(key)

    def on_mouse_motion(self, x, y):
        # Calculate relative mouse displacement
        self.dx = x - self.last_mouse_x
        self.dy = y - self.last_mouse_y
        self.last_mouse_x = x
        self.last_mouse_y = y

        # Warp cursor back to center after processing motion
        if self.window_focused:
            self.warp_cursor_to_center()

    def on_splats_received(self, splats: Splats, memory_slot: int, slot_to_replace: int = -1):
        self.buffer_allocation_tasks.append((memory_slot, slot_to_replace, Splats(splats).cuda()))
        
    def _process_allocation_tasks(self, ns_time_budget: float = 5 * 1e6):
        t0 = time.time_ns()

        while (time.time_ns() - t0) < ns_time_budget and len(self.buffer_allocation_tasks) > 0:
            # memory_slot = max(self.buffer_allocation_tasks.keys(), key=lambda x: self.priorities[x])
            # data = self.buffer_allocation_tasks.pop(memory_slot)
            memory_slot, to_replace, data = self.buffer_allocation_tasks.pop(0)

            client_slot_to_replace = -1
            if self.buffer.full:
                client_slot_to_replace = self.client_memory_slots[to_replace]
                self.client_memory_slots.pop(to_replace) # Mark the slot as free
            

            # data["sh0"][:] = torch.tensor([min(max(-self.priorities[memory_slot], 0), 1.0), min(max(self.priorities[memory_slot], 0) / 0.25, 1.0), 0.0])# set all channels to the same grayscale value
            # data["shN"][:, :] = 0.0  # set all channels to the same grayscale value
            
            # Update memory
            # print(f"Adding splats {memory_slot}")
            client_memory_slot = self.buffer.add(data, client_slot_to_replace)

            # Update memory slot 
            self.client_memory_slots[memory_slot] = client_memory_slot

            # # Update 
            # self.requested[memory_slot] = False


        # ---- TEMP ----

        # grayscale = self.aabb.calculate_priority(camera_state)

        # data['means'][:25_000] = self.maxs[idx][:3]
        # data['means'][25_000:] = self.mins[idx][:3]

        # data["sh0"][:] = torch.tensor([min(max(-self.priorities[memory_slot], 0), 1.0), min(max(self.priorities[memory_slot], 0) / 0.25, 1.0), 0.0])# set all channels to the same grayscale value
        # data["shN"][:, :] = 0.0  # set all channels to the same grayscale value
        
        # ---- ----

        # t_end = time.time_ns()
        # print(f"_process_allocation_tasks() timing:")
        # print(f"  Total: {(t_end - t0) / 1e6:.2f} ms")
        # print(f"    Replace slot: {t_replace_total / 1e6:.2f} ms")
        # print(f"    Pop task: {t_pop_total / 1e6:.2f} ms")
        # print(f"    Add to buffer: {t_add_total / 1e6:.2f} ms")
        # print(f"    Update slots: {t_update_total / 1e6:.2f} ms")

    def rasterize(self, camera_state: CameraState):
        t0 = time.time_ns()
        render = self.runner.rasterize(camera_state, (self.width, self.height))
        t1 = time.time_ns()
        #print(f"Rasterization time: {(t1 - t0) / 1e6:.2f} ms")
        self.update_texture(np.flipud(render))             # Update the texture
        t2 = time.time_ns()
        #print(f"Texture update time: {(t2 - t1) / 1e6:.2f} ms")

    def update_texture(self, array):
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture_id)
        gl.glTexImage2D(
            gl.GL_TEXTURE_2D, 0, gl.GL_RGB,
            self.width, self.height, 0,
            gl.GL_RGB, gl.GL_FLOAT, array
        )

    def render(self):
        gl.glClear(gl.GL_COLOR_BUFFER_BIT)
        gl.glEnable(gl.GL_TEXTURE_2D)
        gl.glBindTexture(gl.GL_TEXTURE_2D, self.texture_id)

        # Draw a full-screen quad
        gl.glBegin(gl.GL_QUADS)
        gl.glTexCoord2f(0.0, 0.0); gl.glVertex2f(-1.0, -1.0)
        gl.glTexCoord2f(1.0, 0.0); gl.glVertex2f( 1.0, -1.0)
        gl.glTexCoord2f(1.0, 1.0); gl.glVertex2f( 1.0,  1.0)
        gl.glTexCoord2f(0.0, 1.0); gl.glVertex2f(-1.0,  1.0)
        gl.glEnd()

        glut.glutSwapBuffers()  # Swap buffers to display the rendered frame

    def on_close(self):
        #print("Window closed by user.")
        glut.glutLeaveMainLoop()

    def main_loop(self, _):
        cur_time = time.time_ns()
        dt = (cur_time - self.last_time) / 1e9
        self.last_time = cur_time

        # print(f"Frame time: {dt*1000:.2f} ms, FPS: {1/(dt + 1e-9):.2f}")

        t0 = time.time_ns()
        camera_state = self.camera_controller.get_state()
        self.camera_controller.update(self.keys_pressed, (2.0 * self.dx, 2.0 * self.dy), (self.width, self.height), dt)
        if self.frame % self.send_camera_every == 0:
            if not np.allclose(self.last_camera.c2w, camera_state.c2w, atol=0.1):
                self.client.send_camera(camera_state)
                self.last_camera = camera_state
        self.frame += 1
        t1 = time.time_ns()
        # print(f"Camera update time: {(t1 - t0) / 1e6:.2f} ms")

        self.rasterize(camera_state)
        t2 = time.time_ns()
        # print(f"Rasterization time: {(t2 - t1) / 1e6:.2f} ms")

        self._process_allocation_tasks()
        t3 = time.time_ns()
        # print(f"Allocation time : {(t3 - t2) / 1e6:.2f} ms")
        glut.glutPostRedisplay()               # Mark the window as needing a redraw
        glut.glutTimerFunc(10, self.main_loop, 0)  # Schedule the next update (~60 FPS)
        # print(f"Total time : {(t3 - t0) / 1e6:.2f} ms")

    def run(self):
      self.init_opengl()
      glut.glutTimerFunc(0, self.main_loop, 0)  # Start the loop immediately
      self.last_time = time.time_ns()
      glut.glutMainLoop()

if __name__ == "__main__":
    import cProfile, pstats, io
    from pstats import SortKey

    profile = True
    if profile:
        profile_file = "profile_layer_test.txt"
        pr = cProfile.Profile()
        pr.enable()
    # buffer0 = Buffer.load("results/lapis/360_v2/bicycle/octree/buffer.pkl")
    buffer = Buffer(preallocated_size=BUFFER_MEMORY_SIZE, device='cuda', entry_size=OCTREE_NODE_MAX_GS)

    app = Application(800, 600, buffer, USE_COMPRESSED_SPLATS)
    app.run()

    if profile:
        pr.disable()
        
        s = io.StringIO()
        sortby = SortKey.CUMULATIVE
        ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
        ps.dump_stats(profile_file)

        s = pstats.Stats(profile_file)
        s.sort_stats(SortKey.CUMULATIVE, SortKey.PCALLS).print_stats(100)
    print("Exiting")
    exit(0)