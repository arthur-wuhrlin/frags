import os
import pickle
import time
import torch

from .splats import Splats, custom_deepcopy
from .memory.buffer import Buffer

# ---- TreeNode ----

class TreeNode:
  def __init__(self, depth: int, children: list["TreeNode"] = [], indices: torch.Tensor | None = None, memory_slot: int = -1):
    self.depth = depth
    self.children = children
    self.indices = indices
    self.memory_slot = memory_slot
    self.centroid = None

  @property
  def n_gaussians(self):
    return self.get_indices().numel()

  @property
  def has_memory(self):
    return self.indices != None

  @property
  def is_leaf(self) -> bool:
    return self.children is None
  
  def get_indices(self) -> torch.Tensor:
    """
    Recursively collects and concatenates indices from the current node and its children.
    Returns:
      torch.Tensor: A tensor containing the concatenated indices from the current node and its descendants.
                    If no indices are found, returns an empty tensor of dtype torch.int.
    """
    indices = []
    if not self.is_leaf:
      for child in self.children:
        child_indices = child.get_indices()
        indices.append(child_indices)
    
    if self.has_memory:
      indices.append(self.indices)
    
    if len(indices) > 0:
      return torch.cat(indices, dim=0)
    return torch.empty(0, dtype=torch.int)
  

  def split_all_gaussians(self, splats: Splats, indices: torch.Tensor, chunk_size: int):
    """
    Recursively splits a set of Gaussian components into hierarchical tree nodes.
    Args:
      splats (Splats): The collection of Gaussian components to be split.
      indices (torch.Tensor): Tensor containing the global indices of the Gaussians.
      chunk_size (int): Maximum number of Gaussians allowed per node.
    Returns:
      None
    """
    # First fill memory: assign up to chunk_size gaussians to this node
    added_gaussians = min(splats.n_gaussians, chunk_size)
    new_indices, indices = indices[:added_gaussians], indices[added_gaussians:]

    self.indices = new_indices
    # Extract remaining splats for further splitting
    splats = splats.extract_indices(torch.arange(added_gaussians, splats.n_gaussians))

    # If no gaussians left to split, terminate recursion
    if splats.n_gaussians == 0:
      return

    # Then create children by adaptively splitting remaining gaussians
    means = splats['means']
    self.children = []
    local_indices = torch.arange(means.shape[0])
    # Split remaining gaussians into two groups based on their means
    extracted_indices = _split_adaptive_2(local_indices, means, chunk_size)

    for extracted_indice in extracted_indices:
      if extracted_indice.numel() == 0:
        continue

      # Create child node for each group
      child = TreeNode(self.depth + 1)
      # Map local indices to global indices
      global_indices = indices[extracted_indice]
      # Recursively split child node
      child.split_all_gaussians(splats.extract_indices(extracted_indice), global_indices, chunk_size)

      self.children.append(child)
  
  def generate_contiguous_tree_and_memory(self, indices: torch.Tensor, buffer: Buffer, splats: Splats) -> tuple[list["TreeNode"], Buffer]:
    """
    Generates a contiguous tree structure and manages memory allocation for splats within the tree.
    This method recursively assigns contiguous ranges of indices to each child node, ensuring that all
    gaussians for the current node are covered. For leaf nodes or nodes with memory, it extracts the
    relevant splats, adds them to the buffer, and computes the centroid of the means. The method returns
    a list containing the current node and the updated buffer.
    Args:
      indices (torch.Tensor): A tensor containing indices corresponding to gaussians for this node.
      buffer (Buffer): The buffer object used to store extracted splats.
      splats (Splats): The splats object containing gaussian data.
    Returns:
      tuple[list["TreeNode"], Buffer]: A tuple containing a list with the current node and the updated buffer.
    """
    # Ensure the indices cover all gaussians for this node
    assert indices.numel() == self.n_gaussians, "Range needs to have the same size than n_gaussians"
    
    children = None
    if not self.is_leaf:
      children = []
      # For each child, assign a contiguous range of indices and recursively process
      for child in self.children:
        child_idx_range, indices = indices[:child.n_gaussians], indices[child.n_gaussians:]
        tree_node, buffer = child.generate_contiguous_tree_and_memory(child_idx_range, buffer, splats)
        children += tree_node

    # Update children and indices for this node
    self.children = children
    self.indices = indices

    if self.has_memory:
      # Extract splats for this node and add to buffer
      splats_extracted = splats.extract_indices(self.indices)
      self.memory_slot = buffer.add(splats_extracted)
      # Compute centroid for this node
      self.centroid = splats_extracted["means"].mean(dim=0)
    # Return this node in a list and the updated buffer
    return [self], buffer
  
  @torch.no_grad
  def vectorize(self):
    # Recursively collect all nodes in the tree (self + children)
    def collect_nodes(node: TreeNode):
      nodes = [node]
      if not node.is_leaf:
        for child in node.children:
          nodes.extend(collect_nodes(child))
      return nodes

    nodes = collect_nodes(self)
    centroids = torch.stack([torch.cat([n.centroid, torch.tensor([1.0])]) for n in nodes])
    depths = torch.tensor([n.depth for n in nodes], dtype=torch.int32)
    memory_slots = torch.tensor([n.memory_slot for n in nodes], dtype=torch.int32)

    return torch.nn.ParameterDict({
      'centroids': torch.nn.Parameter(centroids, requires_grad=False),
      'depths': torch.nn.Parameter(depths, requires_grad=False),
      'memory_slot': torch.nn.Parameter(memory_slots, requires_grad=False)
    })
  
  def save(self, filename: str):
    with open(filename, "wb") as f:
      pickle.dump(self, f)

  @staticmethod
  def load(filename: str) -> "TreeNode":
    with open(filename, "rb") as f:
      return pickle.load(f)  

# ---- Splitting ----

def _split(means: torch.nn.Parameter, chunk_size: int):
  """
  Splits a set of mean vectors into two groups along the axis with the largest variance, 
  ensuring that at least one group has a number of elements that is a multiple of `chunk_size`.
  Args:
    means (torch.nn.Parameter): A tensor of shape (N, D) representing N mean vectors of D dimensions.
    chunk_size (int): The desired chunk size for splitting.
  Returns:
    Tuple[torch.Tensor, torch.Tensor]: Two tensors containing the sorted indices of the means in each group.
  Note:
    This function analyzes the distribution of the input mean vectors, identifies the axis with the greatest spread 
    (largest standard deviation), and splits the data along that axis. The split ensures that one of the resulting 
    groups contains a number of elements that is a multiple of `chunk_size`. The indices of the means in each group 
    are returned in sorted order.
  """
  assert means.shape[0] > 0
  # Divide such that the number of element is a multiple of chunk_size in at least on of the half
  n_gs = means.shape[0]

  # First we compute the standard deviation to find on which axis the splats are the most scattered
  mean_position = means.mean(dim=0)
  std = (means ** 2).mean(dim=0) - mean_position ** 2
  axis_index = std.sort(descending=True).indices[0] # We want to get the maximal standard deviation index

  # Split the AABB along the axis with the largest standard deviation
  axis = axis_index.item()

  # We compute the split we will be performing :
  chunk_count = (n_gs + chunk_size - 1) // chunk_size
  n_gs1 = (chunk_count // 2) * chunk_size

  # We now want to sort the gs, along the specified axis
  _, sorted_indices = means[:, axis].sort(descending=False) # In ascending 

  # Compute the indices of each part
  gs_indices_1, gs_indices_2 = sorted_indices[:n_gs1], sorted_indices[n_gs1:]

  # We want to preserve the order of the indices :
  gs_indices_1, _ = gs_indices_1.sort()
  gs_indices_2, _ = gs_indices_2.sort()

  return gs_indices_1, gs_indices_2

def _split_adaptive_2(indices: torch.Tensor, means: torch.nn.Parameter, chunk_size: int):
  """
  Splits a set of indices into two groups based on their means, ensuring each group contains at most `chunk_size` elements.
  This function is typically used in tree construction, where an axis-aligned bounding box (AABB) is recursively split to organize data spatially. The splitting is adaptive, using the provided means to determine how to partition the indices.
  Args:
    indices (torch.Tensor): Tensor containing the global indices to be split.
    means (torch.nn.Parameter): Parameter containing the means used for splitting. Must not be None.
    chunk_size (int): Maximum number of elements allowed in each split group.
  Returns:
    Tuple[torch.Tensor, torch.Tensor]: Two tensors containing the global indices for each split group.
  """
  assert not means is None
  idx0, idx1 = _split(means, chunk_size)

  # Since we extract means from the means array, we deal with local indices, we need  
  # to compute the global indices
  glob_idx0 = indices[idx0]
  glob_idx1 = indices[idx1]

  return glob_idx0, glob_idx1

# ---- Tree Construction ----

def _build_tree_structure(splats : Splats, chunk_size: int):
  """
  Constructs an tree structure from a set of Gaussian splats.
  Args:
    splats (Splats): A data structure containing Gaussian parameters, including their means.
    chunk_size (int): The maximum number of Gaussians allowed in a single tree node before splitting.
  Returns:
    TreeNode: The root node of the constructed tree representing the hierarchical partitioning of splats.
  Raises:
    AssertionError: If the input splats contain no means (i.e., means.shape[0] == 0).
  """
  means: torch.Tensor = splats['means']
  assert means.shape[0] > 0
  print(f"Building tree from scene with {means.shape[0]} gaussians")
  t0 = time.time_ns()

  root = TreeNode(depth=0)
  if splats.n_gaussians <= chunk_size:
    return root
  
  root.split_all_gaussians(splats, torch.arange(splats['means'].shape[0]), chunk_size)
  t1 = time.time_ns()
  print(f"Splitting gaussians took {(t1 - t0) / 1e6:.2f}ms.")
  
  return root

def _create_contiguous_buffer_memory_and_tree(splats: Splats, tree: TreeNode) -> tuple[TreeNode, Buffer]:
  t0 = time.time_ns()
  ordered_indices = tree.get_indices()
  t1 = time.time_ns()
  print(f"Extracting indices took {(t1 - t0) / 1e6:.2f}ms.")
  splats.reorder(ordered_indices)
  t2 = time.time_ns()
  print(f"Reordering splats took {(t2 - t1) / 1e6:.2f}ms.")

  buffer = Buffer(splats.n_gaussians)
  [tree], buffer = tree.generate_contiguous_tree_and_memory(torch.arange(splats.n_gaussians), buffer, splats)
  
  return tree, buffer

def build_tree(splats: Splats, chunk_size: int, save: bool = False, dir: str | None = None) -> tuple[TreeNode, Buffer]:
  """
  Constructs a hierarchical tree structure from the given Splats data and creates a contiguous buffer for efficient memory access.
  Args:
    splats (Splats): The input Splats data to be organized into a tree structure.
    chunk_size (int): The size of each chunk for tree construction.
    save (bool, optional): If True, saves the tree and buffer to disk. Defaults to False.
    dir (str | None, optional): Directory path to save the tree and buffer. Must be specified if `save` is True.
  Returns:
    tuple[TreeNode, Buffer]: A tuple containing the constructed tree and the contiguous buffer.
  """
  print("\n=============")
  print("Building tree")  
  t0 = time.time_ns()
  splats_cpu = Splats(custom_deepcopy(splats)).cpu()

  tree = _build_tree_structure(splats_cpu, chunk_size)
  tree, buffer = _create_contiguous_buffer_memory_and_tree(splats_cpu, tree)

  t1 = time.time_ns()
  print(f"Generating final tree and memory took {(t1 - t0) / 1e6:.2f}ms.")

  if save:
    print(f"Saving tree and buffer to {dir}")
    assert dir is not None, "Directory must be specified if save is True"
    os.makedirs(dir, exist_ok=True)
    tree.save(f"{dir}/tree.pkl")
    buffer.save(f"{dir}/buffer.pkl")
  
  print("=============\n")

  return tree, buffer

if __name__ == "__main__":
  """ 
  Tree creation can also be done separately from training, which can be useful for debugging and visualization.
  To create a tree, simply run this file. It will load the splats from the specified path, build the tree structure, 
  create the contiguous buffer memory, and save both the tree and buffer to disk.

  Don't forget to update the IN_SPLATS_FILEPATH and OUT_DIR variables to point to the correct locations for your 
  splats and where you want to save the tree and buffer.
  """

  IN_SPLATS_FILEPATH = "results/lapis/360_v2/bicycle/pt/splats_9999.pt"
  OUT_DIR = "results/lapis/360_v2/bicycle/tree"

  splats = Splats().load(IN_SPLATS_FILEPATH, weights_only=False).cpu()
  
  tree = _build_tree_structure(splats, 65_536)
  tree, buffer = _create_contiguous_buffer_memory_and_tree(splats, tree)

  os.makedirs(OUT_DIR, exist_ok=True)
  tree.save(f"{OUT_DIR}/tree.pkl")
  buffer.save(f"{OUT_DIR}/buffer.pkl")