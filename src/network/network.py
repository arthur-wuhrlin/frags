from typing import Callable
import zmq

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
    

# NetworkEntity class for representing network entities
class NetworkEntity:
  def __init__(self, port:int, bind_socket: bool = False, listening_timeout: int | None = None):
    self.sub = ZMQSocket(zmq.SUB, port, bind_socket, listening_timeout)
    self.pub = ZMQSocket(zmq.PUB, port, bind_socket, listening_timeout)

    self.listeners: dict[bytes, Callable[[list[bytes]], None]] = {}

  def register_listener(self, filter: bytes, callback: Callable[[list[bytes]], None]) -> None:
    """
    Registers a listener for incoming messages that match the given filter.

    Args:
      filter (bytes): A byte sequence used to identify the messages to listen for.
      callback (callable): A function to call when a matching message is received.

    Returns:
      None
    """
    pass

  def send(self, filter: bytes, data: list[bytes]) -> None:
    """
    Sends a list of data fragments over the network using Socket.send_pyobj.
    The filter is used as a prefix to identify the receiver.

    Args:
      filter (bytes): A byte sequence used to identify the receiver of the data to be sent.
      data (list[bytes]): A list of byte sequences representing the data fragments to be sent.

    Returns:
      None
    """
    pass

  def on_receive(self, filter: bytes, data: list[bytes]) -> None:
    """
    Handles the reception of a list of data fragments over the network.

    Args:
      filter (bytes): A byte sequence used to identify the receiver of the data.
      data (list[bytes]): A list of byte sequences representing the received data fragments.

    Returns:
      None
    """
    pass
