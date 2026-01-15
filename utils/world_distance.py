import numpy as np

def get_world_distance(data, robot_body_name, target_body_name):
    """
    MuJoCo 월드 좌표 기준 거리 계산 (x, y 평면)
    """
    robot_pos = data.body(robot_body_name).xpos
    target_pos = data.body(target_body_name).xpos

    # 평면 거리만 사용
    dist = np.linalg.norm(robot_pos[:2] - target_pos[:2])
    return float(dist)