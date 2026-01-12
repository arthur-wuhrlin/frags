class SlotPool:
  def __init__(self):
    self._pool = []
    self._max_slot = -1
  
  def _add_new_slot(self):
    self._max_slot += 1
    self._pool.append(self._max_slot)
  
  def pop(self):
    if len(self._pool) == 0:
      self._add_new_slot()
    
    return self._pool.pop()
  
  def push(self, slot_number):
    assert slot_number < self._max_slot + 1
    self._pool.append(slot_number)