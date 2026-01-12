import threading
from typing import Callable
import zmq
import torch
import numpy as np
import struct

from ..camera import CameraState
from .compression import PngCompression
from ..constants import SPLATS_PORT, CAMERA_PORT

# Encoder for Splats
class IntTupleEncoder:
  """
  Encoder/decoder for tuples of integers to/from bytes.
  Used for sending metadata (e.g., memory_slot, replace_slot) over the network.
  """
  @staticmethod
  def encode(tup: tuple[int, ...]) -> list[bytes]:
    """
    Encode a tuple of ints into bytes.
    First 4 bytes: length of tuple (N).
    Next N * 4 bytes: int values (32-bit).
    Returns a list with a single bytes object.
    """
    n = len(tup)
    # pack length + all ints
    return [struct.pack(f"<I{n}i", n, *tup)]

  @staticmethod
  def decode(data: bytes) -> tuple[int, ...]:
    """
    Decode bytes back into tuple of ints.
    Reads first 4 bytes for length, then unpacks N ints.
    """
    n = struct.unpack("<I", data[:4])[0]
    values = struct.unpack(f"<{n}i", data[4:])
    return values

class TorchDtypeEncoder:
  """
  Encoder/decoder for torch.dtype objects to/from bytes.
  Used for transmitting tensor dtype information.
  """
  @staticmethod
  def encode(dtype: torch.dtype) -> list[bytes]:
    """
    Encode torch.dtype as its string representation in bytes.
    Returns a list with a single bytes object.
    """
    return [dtype.__str__().encode()]

  @staticmethod
  def decode(bytes: list[bytes]) -> torch.dtype:
    """
    Decode bytes back into torch.dtype.
    Matches string to torch dtype.
    """
    match bytes[0]:
      case b"torch.uint8": return torch.uint8
      case b"torch.uint32": return torch.uint32
      case b"torch.int32": return torch.int32
      case b"torch.float32": return torch.float32
      case b"torch.bool": return torch.bool
    raise NotImplementedError(f"dtype {bytes[0]} not recognized")

class TensorEncoder:
  """
  Encoder/decoder for torch.Tensor objects to/from bytes.
  Used for transmitting tensor data over the network.
  """
  @staticmethod
  def encode(tensor: torch.Tensor) -> list[bytes]:
    """
    Encode a tensor into bytes:
      - shape (as bytes)
      - dtype (as bytes)
      - raw data (as contiguous numpy array)
    Returns a list of three bytes objects.
    """
    return IntTupleEncoder.encode(tensor.shape) + \
           TorchDtypeEncoder.encode(tensor.dtype) + \
           [np.ascontiguousarray(tensor.detach().cpu().numpy())]

  @staticmethod
  def decode(bytes: list[bytes]) -> torch.Tensor:
    """
    Decode bytes back into a torch.Tensor.
    Expects:
      - bytes[0]: shape
      - bytes[1]: dtype
      - bytes[2]: raw data
    """
    shape = IntTupleEncoder.decode(bytes[0])
    dtype = TorchDtypeEncoder.decode([bytes[1]])
    tensor = torch.reshape(torch.frombuffer(bytes[2], dtype=dtype, requires_grad=False), shape=shape)
    return tensor

class ParameterEncoder:
  """
  Encoder/decoder for torch.nn.Parameter objects to/from bytes.
  Used for transmitting model parameters.
  """
  @staticmethod
  def encode(param: torch.nn.Parameter) -> list[bytes]:
    """
    Encode a torch.nn.Parameter using TensorEncoder.
    Returns a list of bytes.
    """
    return TensorEncoder.encode(param)

  @staticmethod
  def decode(bytes: list[bytes]) -> torch.nn.Parameter:
    """
    Decode bytes back into a torch.nn.Parameter.
    """
    return torch.nn.Parameter(TensorEncoder.decode(bytes), requires_grad=False)

class ParameterDictEncoder:
  """
  Encoder/decoder for torch.nn.ParameterDict objects to/from bytes.
  Used for transmitting collections of named parameters.
  """
  @staticmethod
  def encode(paramDict: torch.nn.ParameterDict) -> list[bytes]:
    """
    Encode a ParameterDict:
      - For each key/parameter pair:
        - key as bytes
        - parameter as bytes (TensorEncoder)
    Returns a flat list of bytes.
    """
    keys = list(paramDict.keys())
    params = list(paramDict.values())

    byte_list = []
    for key, param in zip(keys, params):
      byte_list += [key.encode()]
      byte_list += ParameterEncoder.encode(param)

    return byte_list

  @staticmethod
  def decode(bytes: list[bytes]) -> torch.nn.ParameterDict:
    """
    Decode bytes back into a torch.nn.ParameterDict.
    Assumes each entry consists of 1 key + 3 parameter bytes.
    """
    paramDict = {}
    half_n_entry = len(bytes) // 4
    for i in range(half_n_entry):
      key = bytes[4 * i].decode()
      param = ParameterEncoder.decode(bytes[4 * i + 1:4 * i + 4])
      paramDict[key] = param
    return torch.nn.ParameterDict(paramDict)

# ZMQSocket class for managing ZeroMQ sockets
class ZMQSocket:
  def __init__(self, socket_type:int, port:int, bind_socket: bool = False, listening_timeout: int | None = None):

    self.port = port
    self.socket_type = socket_type
    self.context = zmq.Context.instance()
    self.socket = self.context.socket(self.socket_type)
    if listening_timeout is not None:
      self.socket.RCVTIMEO = listening_timeout  # Set a timeout of 1 second for receiving messages

    if bind_socket:
      self.socket.bind(f"tcp://*:{port}")
    else:
      self.socket.connect(f"tcp://localhost:{port}")
    
class NetworkEntity:
  """
  Represents a network entity that can send and receive camera states and splats
  using ZeroMQ sockets. Handles encoding/decoding and bandwidth tracking.
  """

  def __init__(self, bind_socket: bool = False, listening_timeout: int | None = None):
    """
    Initializes the NetworkEntity with PUB/SUB sockets and listener registry.

    Args:
      bind_socket (bool): Whether to bind sockets (server) or connect (client).
      listening_timeout (int | None): Timeout for receiving messages.
    """
    port_sub = CAMERA_PORT if bind_socket else SPLATS_PORT
    port_pub = SPLATS_PORT if bind_socket else CAMERA_PORT

    print(f"Creating sub socket on port {port_sub}")
    self.sub = ZMQSocket(zmq.SUB, port_sub, bind_socket, listening_timeout)
    self.sub.socket.setsockopt_string(zmq.SUBSCRIBE, "")  # Subscribe to all messages

    print(f"Creating pub socket on port {port_pub}")
    self.pub = ZMQSocket(zmq.PUB, port_pub, bind_socket, listening_timeout)

    self.listeners: dict[str, Callable[[object], None]] = {}

  def start_camera_listener(self):
    """
    Starts a thread to listen for incoming camera state messages.
    """
    threading.Thread(target=self._listen_to_camera).start()

  def start_splats_listener(self):
    """
    Starts a thread to listen for incoming splats messages.
    """
    threading.Thread(target=self._listen_to_splats).start()

  def start_compressed_splats_listener(self):
    """
    Starts a thread to listen for incoming compressed splats messages.
    """
    threading.Thread(target=self._listen_to_compressed_splats).start()

  def _listen_to_camera(self):
    """
    Internal method to continuously receive camera state messages.
    Calls on_receive_camera when a message is received.
    """
    while True:
      try:
        message = self.sub.socket.recv_json()
        self.on_receive_camera(message)
      except zmq.Again:
        continue

  def _listen_to_splats(self):
    """
    Internal method to continuously receive splats messages.
    Calls on_receive_splats when a message is received.
    """
    while True:
      try:
        encoded_splats = []
        for i in range(25):
          message = self.sub.socket.recv()
          encoded_splats.append(message)
        self.on_receive_splats(encoded_splats)
      except zmq.Again:
        continue

  def _listen_to_compressed_splats(self):
    """
    Internal method to continuously receive compressed splats messages.
    Calls on_receive_compressed_splats when a message is received.
    """
    while True:
      try:
        memory_slot, replace_slot = IntTupleEncoder.decode(self.sub.socket.recv())

        meta = self.sub.socket.recv()
        means_l = self.sub.socket.recv()
        means_u = self.sub.socket.recv()
        scales = self.sub.socket.recv()
        quats = self.sub.socket.recv()
        opacities = self.sub.socket.recv()
        sh0 = self.sub.socket.recv()
        shN = self.sub.socket.recv()

        dic = {
          "meta": meta,
          "means": [means_l, means_u],
          "scales": scales,
          "quats": quats,
          "opacities": opacities,
          "sh0": sh0,
          "shN": shN
        }
        self.on_receive_compressed_splats(dic, memory_slot, replace_slot)
      except zmq.Again:
        continue

  def register_listener(self, filter: str, callback: Callable[[object], None]) -> None:
    """
    Registers a listener for incoming messages that match the given filter.

    Args:
      filter (str): Identifier for the message type.
      callback (Callable): Function to call when a matching message is received.
    """
    self.listeners[filter] = callback

  def send_camera(self, camera_state: CameraState) -> None:
    """
    Sends a camera state over the network using PUB socket.

    Args:
      camera_state (CameraState): The camera state to send.
    """
    message = {
        "fov": camera_state.fov,
        "aspect": camera_state.aspect,
        "c2w": camera_state.c2w.tolist()
    }
    self.pub.socket.send_json(message)

  def send_splats(self, encoded_splats: list[bytes], memory_slot: int, replace_slot: int) -> None:
    """
    Sends splats data over the network using PUB socket.

    Args:
      splats (Splats): The splats data to send.
      memory_slot (int): Memory slot identifier.
      replace_slot (int): Replace slot identifier.
    """
    encoded_message = encoded_splats + IntTupleEncoder.encode((memory_slot, replace_slot))

    for encoded_bytes in encoded_message:
      self.pub.socket.send(encoded_bytes)

  def send_compressed(self, compressed_splats: dict[str, bytes], memory_slot: int, replace_slot: int):
    """
    Sends compressed splats data over the network using PUB socket.

    Args:
      compressed_splats (dict[str, bytes]): Dictionary of compressed splats data.
      memory_slot (int): Memory slot identifier.
      replace_slot (int): Replace slot identifier.
    """
    memory_message = IntTupleEncoder.encode((memory_slot, replace_slot))[0]
    self.pub.socket.send(memory_message)

    self.pub.socket.send(compressed_splats["meta"])
    self.pub.socket.send(compressed_splats["means"][0])
    self.pub.socket.send(compressed_splats["means"][1])
    self.pub.socket.send(compressed_splats["scales"])
    self.pub.socket.send(compressed_splats["quats"])
    self.pub.socket.send(compressed_splats["opacities"])
    self.pub.socket.send(compressed_splats["sh0"])
    self.pub.socket.send(compressed_splats["shN"])

  def on_receive_camera(self, camera_state: CameraState) -> None:
    """
    Handles the reception of a camera state message.

    Args:
      camera_state (CameraState): The received camera state.
    """
    camera_state = CameraState(camera_state["fov"], camera_state["aspect"], np.array(camera_state["c2w"]))
    self.listeners["camera"](camera_state)

  def on_receive_splats(self, encoded_splats: list[bytes]) -> None:
    """
    Handles the reception of splats data.

    Args:
      encoded_splats (list[bytes]): List of encoded splats data.
    """
    memory_slot, replace_slot = IntTupleEncoder.decode(encoded_splats.pop())
    splats = ParameterDictEncoder.decode(encoded_splats)
    self.listeners["splats"](splats, memory_slot, replace_slot)

  def on_receive_compressed_splats(self, received_dict: dict[str, bytes], memory_slot: int, replace_slot: int) -> None:
    """
    Handles the reception of compressed splats data.

    Args:
      received_dict (dict[str, bytes]): Dictionary of received compressed splats.
      memory_slot (int): Memory slot identifier.
      replace_slot (int): Replace slot identifier.
    """
    splats = PngCompression().decompress(received_dict)
    self.listeners["splats"](splats, memory_slot, replace_slot)
    
