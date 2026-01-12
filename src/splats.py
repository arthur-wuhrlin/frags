import torch
from copy import deepcopy

class Splats(torch.nn.ParameterDict):
  """
  Splats is a specialized container for managing a set of Gaussian splats, each represented by a collection of learnable or fixed parameters. 
  It extends torch.nn.ParameterDict to store and manipulate parameters such as means, scales, quaternions, opacities, and spherical harmonics coefficients (sh0, shN) for a group of 3D Gaussian primitives.
  This class provides utility methods for:
  - Extracting subsets of splats by range or indices.
  - Merging multiple Splats objects into one.
  - Expanding the set by adding new Gaussians.
  - Reordering splats according to a given index permutation.
  - Saving and loading splats to and from disk.
  Splats ensures that all parameter tensors are consistent in their leading dimension (number of splats) and that the required keys are present. 
  It is designed for use in neural rendering or 3D scene representation tasks where efficient management and manipulation of large sets of Gaussian primitives is required.
  """

  def __init__(self, splats : torch.nn.ParameterDict | dict[str, torch.Tensor] | None = None, size: int = 0):
    if splats is None:
      splats = torch.nn.ParameterDict({
        # TODO : WARNING USE 1e11 BECAUSE FIRST TEST IN CUDAS KERNEL : CLIPPING FAR_PLANE = 1e10
        # TO BE CHANGED IF THIS THRESHOLD IS CHANGED
        # SAME APPLIED TO BUFFER
        "means" : torch.nn.Parameter(1e11 * torch.ones(size, 3), requires_grad=False),
        "scales" : torch.nn.Parameter(torch.zeros(size, 3), requires_grad=False), 
        "quats" : torch.nn.Parameter(torch.zeros(size, 4), requires_grad=False), 
        "opacities" : torch.nn.Parameter(torch.zeros(size), requires_grad=False), 
        "sh0" : torch.nn.Parameter(torch.zeros(size, 1, 3), requires_grad=False), 
        "shN" : torch.nn.Parameter(torch.zeros(size, 15, 3), requires_grad=False),
      })
    # Sanity check
    assert not splats or {"means", "scales", "quats", "opacities", "sh0", "shN"} == set(splats.keys()), f"A SplatsLayer must have exactly {'means', 'scales', 'quats', 'opacities', 'sh0', 'shN'} as keys. Keys found : {set(splats.keys())}"

    lengths = [v.shape[0] for v in splats.values()]
    assert all(l == lengths[0] for l in lengths), "All splats_layer values must have the same dim 0 length"
    super().__init__(splats)
  
  def get_range(self, indices):
    return Splats({key: torch.nn.Parameter(params[indices], requires_grad=params.requires_grad) for key, params in self.items()})

  def extract_indices(self, indices: torch.Tensor):
    return Splats({key: torch.nn.Parameter(params[indices], requires_grad=params.requires_grad) for key, params in self.items()})

  def merge(self, others: list["Splats"]):
    """
    Merges a list of Splats objects into self by concatenating all parameters along dim 0.
    Args:
      others (list[Splats]): A list of Splats objects to merge with self.
    Raises:
      ValueError: If the Splats objects have incompatible shapes.
    """
    if not others:
      return self
    all_splats = [self] + others
    keys = set(self.keys())
    assert all(set(s.keys()) == keys for s in all_splats), "All Splats must have the same keys"
    for key in keys:
      merged_param = torch.cat([s[key].data for s in all_splats], dim=0)
      requires_grad = any(s[key].requires_grad for s in all_splats)
      self[key] = torch.nn.Parameter(merged_param, requires_grad=requires_grad)
    return self

  def expand(self, size: int | None = None, dsize: int | None = None):
    """
    Expands the current set of Gaussians by adding new ones.
    Args:
      size (int, optional): The desired total number of Gaussians after expansion.
      dsize (int, optional): The number of new Gaussians to add.
    Raises:
      AssertionError: If both `size` and `dsize` are None.
    Notes:
      - Either `size` or `dsize` must be provided.
      - If `dsize` is not specified, it is computed as `size - self.n_gaussians`.
      - New Gaussians are created and merged into the current set.
    """
    assert not (size is None and dsize is None), "One of size and dsize must be not None"

    if dsize == None:
      dsize = size - self.n_gaussians
    
    new_gaussians = [Splats(size=dsize)]
    self.merge(new_gaussians)

  def reorder(self, indices: torch.Tensor):
    assert indices.numel() == self.n_gaussians, f"{indices.numel()} != {self.n_gaussians}"
    # Reorder torch.nn.ParameterDict
    reordered = torch.nn.ParameterDict({key: torch.nn.Parameter(param[indices]) for key, param in self.items()})

    self.clear()
    self.update(reordered)
  
  def __eq__(self, value: object) -> bool:
    if not isinstance(value, Splats):
      raise NotImplementedError(f"Cannot compare Splats with {type(value)}")
    eq = self.keys() == value.keys()
    for key in self:
      eq = eq and (self[key] == value[key]).all()
    return eq
  
  def save(self, filepath):
    torch.save(dict(self), filepath)

  @staticmethod
  def load(filepath, **kwargs):
    dic = torch.load(filepath, **kwargs)
    splats = Splats(dic)

    return splats
  
  @property
  def n_gaussians(self):
    return self["means"].shape[0]
  
def cat(params_0: torch.nn.ParameterDict, params_1: torch.nn.ParameterDict):
  assert set(params_0.keys()) == set(params_1.keys()), "Both ParameterDicts must have the same keys."
  params = params_0.copy()
  for name, param in params_1.items():
    if name not in params:
      raise ValueError(f"Parameter {name} does not exist in Layerparams.")
    
    params[name] = torch.nn.Parameter(torch.cat((params[name], param.detach()), dim=0))
  
  return params

def custom_deepcopy(params):
    """
    Custom method to deepcopy only the parameter tensors.
    """
    copied_params = torch.nn.ParameterDict()
    for name, param in params.items():
        copied_params[name] = deepcopy(param)
    return copied_params
 
class TrainingSplatsLayer(torch.nn.ParameterDict):
  """
  A class that represents a collection of splats, each with its own set of parameters.
  """

  def __init__(self, params: torch.nn.ParameterDict, frozen_params: torch.nn.ParameterDict | None = None, trainable_params: list[str] = None, *args, **kwargs):
    if not frozen_params is None:
      params = cat(frozen_params, params)
    super().__init__(params, *args, **kwargs)

    self.last_update = custom_deepcopy(params)

    self.frozen_params_idx = next(iter(frozen_params.values())).shape[0] if frozen_params else 0
    self.trainable_params = trainable_params or []
    if not "opacities" in self.trainable_params:
      self.trainable_params += ["opacities"]
    
    self.opacity_map = torch.ones(size=(self.frozen_params_idx,), dtype=torch.bool)
  
  def get_layer(self):
    layer = {}
    for key, param in self.items():
      layer[key] = param[self.frozen_params_idx:]
    
    return torch.nn.ParameterDict(layer)
  
  def freeze(self, optimizer):
    for group in optimizer.param_groups:
      if group["name"] in self.trainable_params:
        continue
      for param in group["params"]:
        if param.grad is not None:
          param.grad[:self.frozen_params_idx] = 0
  
  def mask_frozen_parameters(self, device="cpu"):
    mask = torch.ones(self["means"].shape[0], dtype=torch.bool, device=device)
    if self.frozen_params_idx > 0:
      mask[:self.frozen_params_idx] = False
    return mask

  def update_frozen_parameters(self, mask: torch.Tensor):
    self.opacity_map[self.opacity_map.clone()] = ~mask.to(self.opacity_map.device)
    print(f"Initial number of frozen parameters {self.frozen_params_idx}, pruned {mask.sum().item()}, {self.opacity_map.sum().item()} remaining")
    self.frozen_params_idx = self.opacity_map.sum().item()

  def print_changes(self):
    print("\n========== LayerSplats Parameter Change Summary ==========")
    for name, param in self.items():
      frozen_params_changed = (param[:self.frozen_params_idx].to("cpu") != self.last_update[name][:self.frozen_params_idx].to("cpu")).any()
      trainable_params_changed = param.shape != self.last_update[name].shape
      if not trainable_params_changed:
        trainable_params_changed |= (param[self.frozen_params_idx:].to("cpu") != self.last_update[name][self.frozen_params_idx:].to("cpu")).any()

      frozen_str = f"\033[92m{frozen_params_changed}\033[0m" if frozen_params_changed else f"\033[91m{frozen_params_changed}\033[0m"
      trainable_str = f"\033[92m{trainable_params_changed}\033[0m" if trainable_params_changed else f"\033[91m{trainable_params_changed}\033[0m"

      print(f"{name:10} | Frozen changed: {frozen_str} | Trainable changed: {trainable_str}")
    print("=========================================================\n")
    
    self.last_update = custom_deepcopy(self)