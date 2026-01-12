from __future__ import annotations

import dataclasses
import time
from collections.abc import Coroutine
from typing import Callable, TypeVar, Tuple

import numpy as np
import numpy.typing as npt

from jaxtyping import Float32
import torch

from viser import transforms as tf
from viser._scene_api import cast_vector
from .utils import normalize_array

CAMERA_STATE_PRECISION = np.float32

@dataclasses.dataclass
class CameraState(object):
    fov: float
    aspect: float
    c2w: Float32[np.ndarray, "4 4"]

    @property
    def near(self):
        return 0.1
    
    @property
    def far(self):
        return 1e10
    
    @property
    def position(self):
        return - self.c2w[:3, 3]

    def get_K(self, img_wh: Tuple[int, int]) -> Float32[np.ndarray, "3 3"]:
        W, H = img_wh
        focal_length = H / 2.0 / np.tan(self.fov / 2.0)
        K = np.array(
            [
                [focal_length, 0.0, W / 2.0],
                [0.0, focal_length, H / 2.0],
                [0.0, 0.0, 1.0],
            ]
        )
        return K
    
    @property
    def view_matrix(self) -> torch.Tensor:
        """
        Computes the camera's view matrix as a torch.Tensor.
        This method calculates the transformation matrix that converts world coordinates to camera coordinates,
        incorporating the camera's intrinsic parameters (K matrix), extrinsic parameters (camera-to-world matrix),
        and aspect ratio adjustment. The resulting matrix is normalized and returned as a 4x4 torch.Tensor.
        Returns:
            torch.Tensor: The normalized 4x4 view matrix representing the camera's transformation.
        """

        w2c = torch.linalg.inv(torch.tensor(self.c2w, dtype=torch.float32, requires_grad=False))
        K = torch.tensor(self.get_K((1, 1)), dtype=torch.float32)
        K_prime = torch.eye(4, dtype=torch.float32)
        K_prime[:3, :3] = K
        K = K_prime

        K[0,0] /= self.aspect
        result = K @ w2c
        result /= result[-1, -1].clone()
        return result  

    def compute_viewport_position(self, points: torch.Tensor):
        """
        Transforms a set of 3D points into viewport coordinates using the provided view matrix.
        Args:
            points (torch.Tensor): A tensor of shape (N, 4), where N is the number of points and D is the dimensionality (typically 3 or 4).
            view_mat (torch.Tensor): A tensor of shape (4, D) representing the view transformation matrix.
        Returns:
            torch.Tensor: The transformed points in viewport coordinates, of shape (N, D).
        Note:
            This function assumes that the points are in homogeneous coordinates.
        """
        return points @ self.view_matrix.T

    def __eq__(self, value: CameraState):
        return value.fov == self.fov and \
               value.aspect == self.aspect and \
               np.allclose(value.c2w, self.c2w, atol=1e-6, rtol=1e-6)   


# Copied from gsplat

@dataclasses.dataclass
class _CameraData:
    """Information about a client's camera state."""

    #client: ClientHandle
    wxyz: npt.NDArray[np.float64]
    position: npt.NDArray[np.float64]
    fov: float
    aspect: float
    near: float
    far: float
    look_at: npt.NDArray[np.float64]
    up_direction: npt.NDArray[np.float64]
    update_timestamp: float
    camera_cb: list[Callable[[Camera], None | Coroutine]]


class Camera:
    """A handle for reading and writing the camera state of a particular
    client. Typically accessed via :attr:`ClientHandle.camera`."""

    def __init__(self, ) -> None:
        self._state = _CameraData(
            wxyz=np.zeros(4),
            position=np.zeros(3),
            fov=0.0,
            aspect=0.0,
            near=0.01,
            far=1000.0,
            look_at=np.zeros(3),
            up_direction=np.zeros(3),
            update_timestamp=0.0,
            camera_cb=[],
        )

    @property
    def state(self) -> CameraState:
        c2w = np.concatenate(
            [
                np.concatenate(
                    [tf.SO3(self.wxyz).as_matrix(), self.position[:, None]], 1
                ),
                [[0, 0, 0, 1]],
            ],
            0,
        )
        return CameraState(
            fov=self.fov,
            aspect=self.aspect,
            c2w=c2w,
        )

    @property
    def wxyz(self) -> npt.NDArray[np.float64]:
        """Corresponds to the R in `P_world = [R | t] p_camera`. Synchronized
        automatically when assigned."""
        assert self._state.update_timestamp != 0.0
        return self._state.wxyz

    # Note: asymmetric properties are supported in Pyright, but not yet in mypy.
    # - https://github.com/python/mypy/issues/3004
    # - https://github.com/python/mypy/pull/11643
    @wxyz.setter
    def wxyz(self, wxyz: tuple[float, float, float, float] | np.ndarray) -> None:
        R_world_camera = tf.SO3(np.asarray(wxyz)).as_matrix()
        look_distance = np.linalg.norm(self.look_at - self.position)

        # We're following OpenCV conventions: look_direction is +Z, up_direction is -Y,
        # right_direction is +X.
        look_direction = R_world_camera[:, 2]
        up_direction = -R_world_camera[:, 1]
        right_direction = R_world_camera[:, 0]

        # Minimize our impact on the orbit controls by keeping the new up direction as
        # close to the old one as possible.
        projected_up_direction = (
            self.up_direction
            - float(self.up_direction @ right_direction) * right_direction
        )
        up_cosine = float(up_direction @ projected_up_direction)
        if abs(up_cosine) < 0.05:
            projected_up_direction = up_direction
        elif up_cosine < 0.0:
            projected_up_direction = up_direction

        new_look_at = look_direction * look_distance + self.position

        # Update lookat and up direction.
        self.look_at = new_look_at
        self.up_direction = projected_up_direction

        # The internal camera orientation should be set in the look_at /
        # up_direction setters. We can uncomment this assert to check this.
        # assert np.allclose(self._state.wxyz, wxyz) or np.allclose(
        #     self._state.wxyz, -wxyz
        # )

    @property
    def position(self) -> npt.NDArray[np.float64]:
        """Corresponds to the t in `P_world = [R | t] p_camera`. Synchronized
        automatically when assigned.

        The `look_at` point and `up_direction` vectors are maintained when updating
        `position`, which means that updates to `position` will often also affect `wxyz`.
        """
        assert self._state.update_timestamp != 0.0
        return self._state.position

    @position.setter
    def position(self, position: tuple[float, float, float] | np.ndarray) -> None:
        position_array = np.asarray(position)

        if np.allclose(position_array, self._state.position):
            return
        offset = position_array - np.array(self.position)  # type: ignore
        self._state.position = position_array

        position_tuple = cast_vector(position, 3)
        # self._state.client._websock_connection.queue_message(
        #     _messages.SetCameraPositionMessage(position_tuple)
        # )
        self.look_at = np.array(self.look_at) + offset
        self._state.update_timestamp = time.time()

    def _update_wxyz(self) -> None:
        """Compute and update the camera orientation from the internal look_at, position, and up vectors."""
        z = self._state.look_at - self._state.position
        if (z != 0.0).any():
            z /= np.linalg.norm(z)
        y = tf.SO3.exp(z * np.pi) @ self._state.up_direction
        y = y - np.dot(z, y) * z
        if (y != 0.0).any():
            y /= np.linalg.norm(y)
        x = np.cross(y, z)
        self._state.wxyz = tf.SO3.from_matrix(np.stack([x, y, z], axis=1)).wxyz.astype(
            np.float64
        )

    @property
    def fov(self) -> float:
        """Vertical field of view of the camera, in radians. Synchronized automatically
        when assigned."""
        assert self._state.update_timestamp != 0.0
        return self._state.fov

    @fov.setter
    def fov(self, fov: float) -> None:
        if np.allclose(self._state.fov, fov):
            return
        self._state.fov = fov
        self._state.update_timestamp = time.time()
        # self._state.client._websock_connection.queue_message(
        #     _messages.SetCameraFovMessage(fov)
        # )

    @property
    def near(self) -> float:
        """Near clipping plane distance. Synchronized automatically when
        assigned."""
        assert self._state.update_timestamp != 0.0
        return self._state.near

    @near.setter
    def near(self, near: float) -> None:
        if np.allclose(self._state.near, near):
            return
        self._state.near = near
        self._state.update_timestamp = time.time()
        # self._state.client._websock_connection.queue_message(
        #   _messages.SetCameraNearMessage(near)
        # )

    @property
    def far(self) -> float:
        """Far clipping plane distance. Synchronized automatically when
        assigned."""
        assert self._state.update_timestamp != 0.0
        return self._state.far

    @far.setter
    def far(self, far: float) -> None:
        if np.allclose(self._state.far, far):
            return
        self._state.far = far
        self._state.update_timestamp = time.time()
        # self._state.client._websock_connection.queue_message(
        #     _messages.SetCameraFarMessage(far)
        # )

    @property
    def aspect(self) -> float:
        """Canvas width divided by height. Not assignable."""
        assert self._state.update_timestamp != 0.0
        return self._state.aspect

    @property
    def update_timestamp(self) -> float:
        assert self._state.update_timestamp != 0.0
        return self._state.update_timestamp

    @property
    def look_at(self) -> npt.NDArray[np.float64]:
        """Look at point for the camera. Synchronized automatically when set."""
        assert self._state.update_timestamp != 0.0
        return self._state.look_at

    @look_at.setter
    def look_at(self, look_at: tuple[float, float, float] | np.ndarray) -> None:
        look_at_array = np.asarray(look_at)
        if np.allclose(self._state.look_at, look_at_array):
            return
        self._state.look_at = look_at_array
        self._state.update_timestamp = time.time()
        self._update_wxyz()
        # self._state.client._websock_connection.queue_message(
        #     _messages.SetCameraLookAtMessage(cast_vector(look_at, 3))
        # )

    @property
    def up_direction(self) -> npt.NDArray[np.float64]:
        """Up direction for the camera. Synchronized automatically when set."""
        assert self._state.update_timestamp != 0.0
        return self._state.up_direction

    @up_direction.setter
    def up_direction(
        self, up_direction: tuple[float, float, float] | np.ndarray
    ) -> None:
        up_direction_array = np.asarray(up_direction)
        if np.allclose(self._state.up_direction, up_direction_array):
            return
        self._state.up_direction = np.asarray(up_direction_array)
        self._update_wxyz()
        self._state.update_timestamp = time.time()
        # self._state.client._websock_connection.queue_message(
        #     _messages.SetCameraUpDirectionMessage(cast_vector(up_direction, 3))
        # )

    def on_update(
        self, callback: Callable[[Camera], NoneOrCoroutine]
    ) -> Callable[[Camera], NoneOrCoroutine]:
        """Attach a callback to run when a new camera message is received.

        The callback can be either a standard function or an async function:
        - Standard functions (def) will be executed in a threadpool.
        - Async functions (async def) will be executed in the event loop.

        Using async functions can be useful for reducing race conditions.
        """
        self._state.camera_cb.append(callback)
        return callback

    # def get_render(
    #     self,
    #     height: int,
    #     width: int,
    #     transport_format: Literal["png", "jpeg"] = "jpeg",
    # ) -> np.ndarray:
    #     """Request a render from a client, block until it's done and received, then
    #     return it as a numpy array. This is an alias for :meth:`ClientHandle.get_render()`.

    #     Args:
    #         height: Height of rendered image. Should be <= the browser height.
    #         width: Width of rendered image. Should be <= the browser width.
    #         transport_format: Image transport format. JPEG will return a lossy (H, W, 3) RGB array. PNG will
    #             return a lossless (H, W, 4) RGBA array, but can cause memory issues on the frontend if called
    #             too quickly for higher-resolution images.
    #     """
    #     return self._state.client.get_render(
    #         height, width, transport_format=transport_format
    #     )

NoneOrCoroutine = TypeVar("NoneOrCoroutine", None, Coroutine)

class CameraController():
    """
    CameraController manages camera movement, orientation, and settings for a 3D scene.
    Args:
        fov (float): Field of view of the camera in degrees.
        look_at (tuple[float, float, float] | np.ndarray, optional): The point the camera is looking at. Defaults to (1., 0., 0.).
        position (tuple[float, float, float] | np.ndarray, optional): The position of the camera in world space. Defaults to (0., 0., 0.5).
        up_direction (tuple[float, float, float] | np.ndarray, optional): The up direction vector for the camera. Defaults to (0., 0., 1.).
        image_wh (tuple[int, int], optional): Image width and height. Defaults to (1000, 800).
        speed (float, optional): Movement speed multiplier. Defaults to 1.0.
        sensitivity (float, optional): Mouse/cursor sensitivity multiplier. Defaults to 1.0.
    """
    def __init__(self, 
                fov: float,
                look_at: tuple[float, float, float] | np.ndarray = (1., 0., 0.),
                position: tuple[float, float, float] | np.ndarray = (0., 0., 0.5),
                up_direction: tuple[float, float, float] | np.ndarray = (0., 0., 1.),
                image_wh: tuple[int, int] = (1000, 800),
                speed: float = 1.0, 
                sensitivity: float = 1.0) -> None:
        self.camera = Camera()
        self.camera.fov = fov
        self.camera.look_at = look_at
        self.camera.position = position
        self.camera.up_direction = up_direction
        self.camera._state.aspect = image_wh[0] / image_wh[1]

        self.image_wh = image_wh
        self.speed = speed
        self.sensitivity = sensitivity

        self.last_cursor_pos = 0,0
    
    def update(self, keys: set, cursor_displacement: tuple, screen_size: tuple, dt: float):
        """
        Updates the camera's position and orientation based on keyboard input and cursor movement.
        Args:
            keys (set): Set of pressed keys, used to determine movement direction.
            cursor_displacement (tuple): Tuple (dx, dy) representing the cursor's movement since the last frame.
            screen_size (tuple): Tuple (width, height) representing the size of the screen, used to normalize cursor movement.
            dt (float): Time delta since the last update, used to scale movement speed.
        Returns:
            bool: True if any movement or rotation occurred (i.e., a key was pressed or the cursor moved), False otherwise.
        Description:
            - Moves the camera in the forward, backward, left, or right direction based on key input.
            - Normalizes movement direction and scales it by the time delta.
            - Updates the camera's rotation if the cursor has moved.
            - Returns whether any movement or rotation was performed during this update.
        """

        displacement = np.zeros(shape=(3))
        forward = self.get_forward()
        right = self.get_right()
        key_pressed = False
        if b'z' in keys or b'w' in keys:
            key_pressed = True
            displacement += forward
        elif b's' in keys:
            key_pressed = True
            displacement -= forward
        if b'd' in keys:
            key_pressed = True
            displacement += right
        elif b'q' in keys or b'a' in keys:
            key_pressed = True
            displacement -= right
        
        if key_pressed:
            displacement = normalize_array(displacement)
            self.move(displacement * dt)
        
        # Update Camera rotation
        cursor_uvs = cursor_displacement[0] / screen_size[0], cursor_displacement[1] / screen_size[1]

        cursor_moved = (cursor_uvs[0] != 0.0) or (cursor_uvs[1] != 0.0)
        if cursor_moved:
            self.set_direction_from_cursor_displacement(cursor_uvs)
        
        return key_pressed or cursor_moved

    def set_position(self, position: np.ndarray) -> None:
        self.camera.position = position
    
    def get_position(self):
        return self.camera.position
    
    def move(self, displacement: np.ndarray):
        self.set_position(self.camera.position + displacement)
    
    def get_forward(self):
        return normalize_array(self.camera.look_at - self.camera.position)

    def get_right(self):
        return np.cross(self.get_forward(), self.camera.up_direction)

    def set_fov(self, fov: float) -> None:
        self.camera.fov = fov

    def set_near(self, near: float) -> None:
        self.camera.near = near

    def set_far(self, far: float) -> None:
        self.camera.far = far

    def set_look_at(self, look_at: tuple[float, float, float]) -> None:
        self.camera.look_at = look_at
    
    def set_direction_from_cursor_displacement(self, cursor: tuple[float, float] | np.ndarray):
        cursor_cam_worldspace = cursor[0] * self.get_right() - cursor[1] * self.camera.up_direction + self.get_forward()
        self.camera.look_at = cursor_cam_worldspace + self.camera.position

    def set_up_direction(self, up_direction: tuple[float, float, float]) -> None:
        self.camera.up_direction = up_direction

    def set_image_wh(self, image_wh: tuple[int, int]):
        self.image_wh = image_wh
        self.camera._state.aspect = image_wh[0] / image_wh[1]

    def get_state(self) -> CameraState:
        return self.camera.state