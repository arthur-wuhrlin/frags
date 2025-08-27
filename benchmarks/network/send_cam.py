import zmq
import pickle
import numpy as np
import dataclasses

@dataclasses.dataclass
class CameraState:
    fov: float
    aspect: float
    c2w: np.ndarray

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, CameraState):
            return False
        return (
            np.isclose(self.fov, other.fov) and
            np.isclose(self.aspect, other.aspect) and
            np.allclose(self.c2w, other.c2w)
        ).__bool__()

def create_camera_state():
    return CameraState(90.0, 1.6, np.eye(4, dtype=np.float32))

# --- Setup sockets ---
def create_sockets():
    ctx = zmq.Context()
    sender = ctx.socket(zmq.PUB)
    receiver = ctx.socket(zmq.SUB)
    sender.bind("inproc://benchmark")
    receiver.connect("inproc://benchmark")
    receiver.setsockopt(zmq.SUBSCRIBE, b"")  # Subscribe to all messages
    return ctx, sender, receiver

# --- Methods to benchmark ---

def send_pickle(sender: zmq.Socket, receiver: zmq.Socket, cam_state: CameraState):
    sender.send_pyobj(cam_state)

def send_recv_pickle(sender: zmq.Socket, receiver: zmq.Socket, cam_state: CameraState):
    sender.send_pyobj(cam_state)
    return receiver.recv_pyobj()

def send_json(sender: zmq.Socket, receiver: zmq.Socket, cam_state: CameraState):
    message = {
        "fov": cam_state.fov,
        "aspect": cam_state.aspect,
        "c2w": cam_state.c2w.tolist()
    }
    sender.send_json(message, flags=zmq.NOBLOCK)

def send_recv_json(sender: zmq.Socket, receiver: zmq.Socket, cam_state: CameraState):
    message = {
        "fov": cam_state.fov,
        "aspect": cam_state.aspect,
        "c2w": cam_state.c2w.tolist()
    }
    sender.send_json(message, flags=zmq.NOBLOCK)
    return receiver.recv_json()

# --- Payloads ---
ctx, sender, receiver = create_sockets()
cam_state = create_camera_state()

def test_output(method, args):
    result = method(*args)
    assert result == cam_state, f"Test failed: {result} != {cam_state}"

# BENCHMARKS variable: method name → (callable, args)
BENCHMARKS = {
    "send_recv_json": { "method": send_recv_json, "args": (sender, receiver, cam_state), "expected": test_output },
    "send_recv_pickle": { "method": send_recv_pickle, "args": (sender, receiver, cam_state), "expected": test_output },
    "send_json": { "method": send_json, "args": (sender, receiver, cam_state), "expected": test_output },
    "send_pickle": { "method": send_pickle, "args": (sender, receiver, cam_state), "expected": test_output },
}