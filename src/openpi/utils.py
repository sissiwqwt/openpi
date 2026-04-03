import numpy as np
from scipy.spatial.transform import Rotation as R, Slerp
import transforms3d as t3d


def pose_6d_to_4x4matrix(pose: np.ndarray) -> np.ndarray:
    mat = np.eye(4)
    quat = t3d.euler.euler2quat(pose[3], pose[4], pose[5])
    mat[:3, :3] = t3d.quaternions.quat2mat(quat)
    mat[:3, 3] = pose[:3]
    return mat


def normalize_vector(v: np.ndarray) -> np.ndarray:
    v_mag = np.linalg.norm(v, axis=1, keepdims=True)
    v_mag = np.maximum(v_mag, 1e-8)
    return v / v_mag


def ortho6d_to_rotation_matrix(ortho6d: np.ndarray) -> np.ndarray:
    x_raw = ortho6d[:, 0:3]
    y_raw = ortho6d[:, 3:6]
    x = normalize_vector(x_raw)
    z = normalize_vector(np.cross(x, y_raw))
    y = np.cross(z, x)
    return np.concatenate((x[:, :, None], y[:, :, None], z[:, :, None]), axis=2)


def pose_6d_to_pose_9d(pose: np.ndarray) -> np.ndarray:
    rot_6d = pose_6d_to_4x4matrix(pose)[:3, :2].T.flatten()
    return np.concatenate((pose[:3], rot_6d), axis=0)


def pose_9d_to_pose_6d(pose: np.ndarray) -> np.ndarray:
    trans = pose[:3]
    rot_6d = pose[3:9].reshape(2, 3)
    rot_mat = np.zeros((3, 3))
    rot_mat[:, 0] = rot_6d[0]
    rot_mat[:, 1] = rot_6d[1]
    rot_mat[:, 2] = np.cross(rot_6d[0], rot_6d[1])
    quat = t3d.quaternions.mat2quat(rot_mat)
    euler = t3d.euler.quat2euler(quat)
    return np.concatenate([trans, euler])


def pose_9d_to_pose_6d_batch(pose: np.ndarray) -> np.ndarray:
    assert pose.shape[1] == 9, "pose should be (N, 9)"
    return np.array([pose_9d_to_pose_6d(p) for p in pose])


def pose_6d_to_pose_9d_batch(pose: np.ndarray) -> np.ndarray:
    assert pose.shape[1] == 6, "pose should be (N, 6)"
    return np.array([pose_6d_to_pose_9d(p) for p in pose])


def interpolate_actions_with_ratio(actions: np.ndarray, N: int):
    t, d = actions.shape
    if d == 6:
        actions = pose_6d_to_pose_9d_batch(actions)
        out = np.zeros((N * t, 9), dtype=actions.dtype)
        out[::N] = actions
        for i in range(t - 1):
            for j in range(1, N):
                ratio = j / N
                out[i * N + j, :3] = (1 - ratio) * actions[i, :3] + ratio * actions[i + 1, :3]
                start_r = ortho6d_to_rotation_matrix(actions[i : i + 1, 3:9])[0]
                end_r = ortho6d_to_rotation_matrix(actions[i + 1 : i + 2, 3:9])[0]
                slerp = Slerp([0, 1], R.from_quat([R.from_matrix(start_r).as_quat(), R.from_matrix(end_r).as_quat()]))
                out[i * N + j, 3:9] = slerp(ratio).as_matrix()[:3, :2].T.flatten()
        out[(t - 1) * N + 1 :] = actions[-1]
        return pose_9d_to_pose_6d_batch(out)

    out = np.zeros((N * t, d), dtype=actions.dtype)
    out[::N] = actions
    for i in range(t - 1):
        for j in range(1, N):
            ratio = j / N
            out[i * N + j] = (1 - ratio) * actions[i] + ratio * actions[i + 1]
    out[(t - 1) * N + 1 :] = actions[-1]
    return out
