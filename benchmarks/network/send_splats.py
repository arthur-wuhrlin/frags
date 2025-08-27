import zmq
import pickle
import numpy as np
from src.splats import Splats

# --- Create Splats ---

def create_splats(size: int):
  return Splats(size=size)

# --- Setup sockets ---
def create_sockets():
    ctx = zmq.Context()
    sender = ctx.socket(zmq.PUB)
    receiver = ctx.socket(zmq.SUB)
    sender.bind("inproc://benchmark")
    receiver.connect("inproc://benchmark")
    receiver.setsockopt(zmq.SUBSCRIBE, b"")
    return ctx, sender, receiver

# --- Methods to benchmark ---
def send_recv_pickle(sender: zmq.Socket, receiver: zmq.Socket, splats: Splats):
  sender.send_pyobj(splats)
  return receiver.recv_pyobj()

def send_pickle(sender: zmq.Socket, receiver: zmq.Socket, splats: Splats):
  sender.send_pyobj(splats)

# --- Payloads ---
ctx, sender, receiver = create_sockets()
splats = create_splats(50_000)

def test_output(method, args):
  result = method(*args)
  assert result.__eq__(splats), f"Test failed: {result} != {splats}"

# BENCHMARKS variable: method name → (callable, args)
BENCHMARKS = {
  "send_pickle": { "method" : send_pickle, "args": (sender, receiver, splats), "expected": test_output },
  "send_recv_pickle": { "method" : send_recv_pickle, "args": (sender, receiver, splats), "expected": test_output },
}