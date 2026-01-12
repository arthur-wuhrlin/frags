import time
import torch

from .compression import get_dir_raw_png_bytes
from .network import NetworkEntity
from ..tree_construction import TreeNode 
from ..memory.buffer import Buffer
from ..camera import CameraState
from ..constants import BUFFER_MEMORY_SIZE, COMPRESSION_DIR, OCTREE_DIR, OCTREE_NODE_MAX_GS

class Server:
  def __init__(self, tree_path: str, use_compressed_splats: bool, compressed_splats_dir: str) -> None:
    # Inits server
    self.server_socket = NetworkEntity(bind_socket = True)
    self.server_socket.register_listener("camera", self.on_camera_receive)

    # Client max slot in buffer
    self.client_slot = BUFFER_MEMORY_SIZE // OCTREE_NODE_MAX_GS

    # Loads tree params
    tree = TreeNode.load(f"{tree_path}/tree.pkl")
    dic = tree.vectorize()

    # Sorts every parameter according to slot number 
    perm = dic['memory_slot'].argsort() 
    self.centroids = dic['centroids'][perm]
    self.depths = dic['depths'][perm]
    self.in_client_buffer = torch.zeros(size=perm.shape, dtype=torch.bool)

    # Loads buffer
    self.use_compressed_splats = use_compressed_splats
    if self.use_compressed_splats:
      self.buffer = get_dir_raw_png_bytes(compressed_splats_dir)
    else:
      self.buffer = Buffer.get_encoded_buffer(f"{tree_path}/buffer.pkl")

    # Starts server
    time.sleep(10)
    self.server_socket.start_camera_listener()  

  @staticmethod
  def _compute_position_priority(points: torch.Tensor, depths: torch.Tensor, camera_state: CameraState, near: float = -10.0, far: float = 1e10):
    viewport_positions = camera_state.compute_viewport_position(points)
    mean_depth = viewport_positions[:, 2:3].mean()
    viewport_positions[:, :2] /= viewport_positions[:, 2:3]

    A = torch.tensor([[-1, 0, 0, 1.0],
                      [0, -1, 0, 1.0],
                      [0, 0, -1, far],
                      [0, 0, 0, 1]])
    
    B = torch.tensor([[1, 0, 0, 0],
                      [0, 1, 0, 0],
                      [0, 0, 1, -near],
                      [0, 0, 0, 1]])

    priorities = (viewport_positions @ A.T) * (viewport_positions @ B.T)
    return 1.0 / (abs(mean_depth) + 1e-6) * priorities.min(dim=1)[0]
  
  def update(self, camera_state: CameraState):
    """
    Computes the nodes to be sent to the server, and the one to be replaced based on the camera view.
    Args: 
      camera_state (CameraState): The camera state used for priority computation
    """
    # Sort node priorities
    self.priorities = self._compute_position_priority(self.centroids, self.depths, camera_state)
    _, sorted_slots = self.priorities.sort(descending=True)

    # Compute the nodes currently in client buffer in priority order
    in_buffer_mask_sorted = self.in_client_buffer[sorted_slots].clone()

    to_request_mask_sorted = ~in_buffer_mask_sorted    # The node that can be requested are not in the buffer
    to_request_mask_sorted[self.client_slot:] = False  # Do not request more than buffer slots

    # The slot remaining are the one not in the buffer, which priority rank them < self.client_slot
    # i.e. they are now relevant enough to be displayed
    to_request = sorted_slots[to_request_mask_sorted]  

    # To be replaced are the slots currently in the buffer, but which index in sorted_slots is higher than the number of available slots
    # i.e. they are no longer relevant enough to be displayed
    low_priority_in_buffer_mask_sorted = in_buffer_mask_sorted.clone()
    low_priority_in_buffer_mask_sorted[:self.client_slot] = False
    to_be_replaced = sorted_slots[low_priority_in_buffer_mask_sorted].tolist()

    for request_slot in to_request:
      request_slot = int(request_slot.item())
      splats = self.buffer.get(request_slot)

      replace_slot = -1
      if len(to_be_replaced) > 0:
        replace_slot = to_be_replaced.pop() 
        self.in_client_buffer[replace_slot] = False

      if self.use_compressed_splats:
        self.server_socket.send_compressed(splats, request_slot, replace_slot)
      else:
        self.server_socket.send_splats(splats, request_slot, replace_slot)
    
    # Update nodes in the client buffer
    # We do not take into account the time of compressing, sending, decompressing,...
    # Everything sent is considered present in the client buffers 
    self.in_client_buffer[to_request] = True
  
  def on_camera_receive(self, camera_state: CameraState):
    self.update(camera_state)
    
if __name__ == "__main__":
  from ..constants import USE_COMPRESSED_SPLATS
  server = Server(OCTREE_DIR, USE_COMPRESSED_SPLATS, COMPRESSION_DIR)