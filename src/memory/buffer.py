import pickle
import time
from typing import Iterable
import torch

from ..splats import Splats
from ..constants import BUFFER_MEMORY_SIZE, OCTREE_NODE_MAX_GS
from .SlotPool import SlotPool

class Buffer:
  def __init__(self, preallocated_size: int = BUFFER_MEMORY_SIZE, device: str = 'cpu', entry_size: int = OCTREE_NODE_MAX_GS, round_memory_size: bool = True):
    self.entry_size = entry_size
    self.slots = int((preallocated_size + self.entry_size - 1) / self.entry_size)
    if round_memory_size:
      preallocated_size = self.slots * self.entry_size
    
    self.size: int = preallocated_size

    self._occupied_entries: list[int] = []
    self._slot_number_pool: SlotPool = SlotPool()

    self._buffer: Splats = Splats(size=self.size).to(device)
    self.clear()

  def get_raw_buffer(self) -> torch.nn.ParameterDict:
    """
    Returns the raw buffer (splats) as a PyTorch tensor.
    """
    return self._buffer

  @property
  def full(self):
    """
    Returns True if the buffer is full (all slots are occupied), False otherwise.
    """
    return len(self._occupied_entries) >= self.slots

  def _get_memory(self, slot: int, keys: list[str] | Iterable[str] | None = None) -> dict | torch.nn.ParameterDict:
    """
    Retrieves the memory (splats) stored at a given slot for the specified keys.

    Args:
      slot (int): The slot index to retrieve from.
      keys (list[str] | Iterable[str] | None): The keys to retrieve. If None, retrieves all keys.

    Returns:
      dict | torch.nn.ParameterDict: The memory for the specified keys at the given slot.
    """
    # By default, set all keys
    if keys is None:
      keys = self._buffer.keys()
    
    dic = {}
    for key in keys:
      dic[key] = torch.nn.Parameter(self._buffer[key][slot * self.entry_size:(slot + 1) * self.entry_size], requires_grad=False)

    return dic

  def _set_memory(self, slot: int, splats: dict|Splats|torch.nn.ParameterDict, keys: list[str]  | Iterable[str] | None = None):
    """
    Sets the memory (splats) at a given slot for the specified keys.

    Args:
      slot (int): The slot index to set.
      splats (dict|Splats|torch.nn.ParameterDict): The splats data to set.
      keys (list[str] | Iterable[str] | None): The keys to set. If None, sets all keys.
    """
    assert slot in self._occupied_entries, f"Slot entry {slot} is not occupied"
    
    # By default, set all keys
    if keys is None:
      keys = splats.keys()

    for key in keys:
      self._buffer[key][slot * self.entry_size:(slot + 1) * self.entry_size] = splats[key]

  def _clear(self, slot: int): 
    """
    Clears the memory at a given slot by resetting the 'means' key to a large value.

    Args:
      slot (int): The slot index to clear.
    """
    # TODO : WARNING USE 1e11 BECAUSE FIRST TEST IN CUDAS KERNEL : CLIPPING FAR_PLANE = 1e10
    # TO BE CHANGED IF THIS THRESHOLD IS CHANGED
    # SAME APPLIED TO BUFFER
    # TO BE DONE : TEST WHICH PARAMETER IS EASIER TO RESET !
    new_means = torch.nn.Parameter(1e11 * torch.ones(size=(self.entry_size, 3)), requires_grad=False)
    self._set_memory(slot=slot, splats={"means": new_means}, keys=["means"])

  def clear(self):
    """
    Clears all occupied slots in the buffer and returns their indices to the slot pool.
    """
    for slot in self._occupied_entries:
      self._slot_number_pool.push(slot)
      self._clear(slot)
    self._occupied_entries.clear()

  def add(self, splats: Splats, slot_to_be_replaced: int | None = None) -> int:
    """
    Adds a new splats entry to the buffer, or replaces an existing slot if specified.

    Args:
      splats (Splats): The splats data to add.
      slot_to_be_replaced (int | None): If specified, replaces this slot.

    Returns:
      int: The slot index where the splats were added.
    """
    if not isinstance(splats, Splats): # TODO : Remove this ?
      splats = Splats(splats)
    
    if splats.n_gaussians < self.entry_size:
      splats.expand(size=self.entry_size)

    if self.full and not slot_to_be_replaced is None:
      # Replace the specified slot
      slot_entry = slot_to_be_replaced
    else:
      slot_entry = self._slot_number_pool.pop()
      self._occupied_entries.append(slot_entry)

    self.set(slot_entry, splats)
    print(f"Splats added at {time.time_ns()}")

    return slot_entry
  
  def remove(self, slot_entry: int, clear: bool = True):
    """
    Removes a slot entry from the buffer, optionally clearing its memory.

    Args:
      slot_entry (int): The slot index to remove.
      clear (bool): Whether to clear the memory at the slot.
    """
    assert slot_entry in self._occupied_entries, f"Slot entry {slot_entry} is not occupied"

    self._slot_number_pool.push(slot_entry)
    if clear:
      # Since the memory is released, the corresponding splats should no longer be visible
      self._clear(slot=slot_entry)
    # The set method, used in _clear needs the slot_entry to find the indices to be cleared
    # We need to remove it after clearing
    self._occupied_entries.remove(slot_entry)

  def set(self, slot_entry: int, splats:Splats|torch.nn.ParameterDict, keys: list[str] | None = None):
    """
    Sets the splats data for a given slot entry.

    Args:
      slot_entry (int): The slot index to set.
      splats (Splats|torch.nn.ParameterDict): The splats data to set.
      keys (list[str] | None): The keys to set. If None, sets all keys.
    """
    assert slot_entry in self._occupied_entries, f"Slot entry {slot_entry} is not occupied"
    n_gaussians = splats.n_gaussians

    if n_gaussians < self.entry_size:
      splats.expand(size=self.entry_size)

    self._set_memory(slot_entry, splats, keys)

  def get(self, slot_entry, keys: list[str] | None = None) -> dict | torch.nn.ParameterDict:
    """
    Retrieves the splats data for a given slot entry.

    Args:
      slot_entry (int): The slot index to retrieve.
      keys (list[str] | None): The keys to retrieve. If None, retrieves all keys.

    Returns:
      dict | torch.nn.ParameterDict: The splats data for the specified keys at the given slot.
    """
    assert slot_entry in self._occupied_entries, f"Slot entry {slot_entry} is not occupied"

    return self._get_memory(slot_entry, keys)
  
  def save(self,filepath: str): 
    with open(filepath, 'wb') as f:
      pickle.dump(self, f)
  
  @staticmethod
  def load(filepath: str) -> "Buffer":
    with open(filepath, 'rb') as f:
      return pickle.load(f)
  
  def encode(self, filepath: str):
    from ..network.network import ParameterDictEncoder

    dic = {}
    for slot in self._occupied_entries:
      splats = self.get(slot)
      dic[slot] = ParameterDictEncoder.encode(splats)

    with open(filepath, 'wb') as f:
      pickle.dump(dic, f)
  
  @staticmethod
  def get_encoded_buffer(filepath: str) -> dict[int, bytes]:
    with open(filepath, 'rb') as f:
      return pickle.load(f)

if __name__ == "__main__":
  buffer = Buffer.load("results/lapis/360_v2/bicycle/octree/buffer.pkl")
  buffer.encode("results/lapis/360_v2/bicycle/octree/buffer_encoded.pkl")