import os
import sys
from queue import Queue

import mujoco as mj
import cv2
import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.getcwd(), "..")))

from utils.mujoco_renderer import MuJoCoViewer
from utils.object_detector import ObjectDetector

# (선택) 있으면 거리(ground-truth) 표시만 해줍니다. 제어에는 절대 쓰지 않습니다.
try:
    from utils.world_distance import get_world_distance
    _HAS_WORLD_DISTANCE = True
except Exception:
    _HAS_WORLD_DISTANCE = False


# -----------------------------
# 카드 body 매핑 (XML 기준)
# -----------------------------
CARD_BODY_MAP = {
    "club":    "card_ace_clubs",
    "diamond": "card_ace_diamonds",
    "heart":   "card_ace_hearts",
    "spade":   "card_ace_spades",
}

# -----------------------------
# LiDAR sensordata 레이아웃 (당신 로그 기준)
#   0..8: IMU(9개)
#   9..368: LiDAR 360개
# -----------------------------
LIDAR_START_IDX = 9
LIDAR_COUNT = 360

# -----------------------------
# 제어 파라미터
# -----------------------------
CAM_FOV_DEG = 60.0            # tb3_burger_sensor.xml camera fovy=60 기준
LIDAR_CUTOFF = 4.0            # xml cutoff와 맞추는 게 안전합니다 (15로 늘리면 가짜처럼 보일 수 있습니다)
STOP_DIST = 0.65              # 이 거리 이내면 "도착"으로 정지
FRONT_COLLISION_DIST = 0.55   # 전방 충돌 회피 임계값

FORWARD_SPEED = 6.0
TURN_SPEED = 4.0

# YOLO bbox 방향으로 “조향”할 때 민감도
STEER_K = 1.4                 # 커질수록 더 민감하게 회전
STEER_DEADBAND = 0.06         # bbox 중심이 거의 중앙이면 직진

# 거리 튐 완화(EMA)
DIST_EMA_ALPHA = 0.25         # 0~1 (작을수록 더 부드럽게)


# ============================================================
# 시각화(패널) - label / conf / lidar_dist (+ optional world_dist)
# ============================================================
def draw_card_panel(img, bbox, label, conf, lidar_dist, world_dist=None):
    x1, y1, x2, y2 = map(int, bbox)

    panel_w = 140
    panel_h = 92
    px = x1
    py = max(0, y1 - panel_h - 6)

    overlay = img.copy()
    cv2.rectangle(overlay, (px, py), (px + panel_w, py + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.65, img, 0.35, 0, img)

    # label
    cv2.putText(img, f"{label}", (px + 6, py + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.60, (255, 255, 255), 1, cv2.LINE_AA)

    # conf
    if conf is not None:
        cv2.putText(img, f"{conf:.2f}", (px + 6, py + 45),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (200, 230, 255), 1, cv2.LINE_AA)

    # lidar distance
    lstr = f"{lidar_dist:.2f} m" if lidar_dist is not None else "--"
    cv2.putText(img, f"LiDAR: {lstr}", (px + 6, py + 68),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (150, 255, 150), 1, cv2.LINE_AA)

    # world distance (optional, debug only)
    if world_dist is not None:
        wstr = f"{world_dist:.2f} m"
        cv2.putText(img, f"GT: {wstr}", (px + 6, py + 88),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 200, 140), 1, cv2.LINE_AA)


# ============================================================
# LiDAR helper
# ============================================================
def _get_lidar_array(sensordata: np.ndarray) -> np.ndarray:
    arr = np.asarray(
        sensordata[LIDAR_START_IDX:LIDAR_START_IDX + LIDAR_COUNT],
        dtype=float
    )
    return arr


def _sanitize_lidar_distance(d: float) -> float | None:
    # MuJoCo rangefinder는 "아무것도 안 맞으면 cutoff"를 주는 경우가 흔합니다.
    if d is None:
        return None
    if not np.isfinite(d):
        return None
    if d <= 0.0:
        return None
    if d >= LIDAR_CUTOFF:
        return None
    return float(d)


def _front_min(lidar: np.ndarray, fov_deg: int = 10) -> float | None:
    # index 0 = 정면이라고 가정 (당신 배열 기준에서 대체로 성립)
    front = np.concatenate([lidar[-fov_deg:], lidar[:fov_deg + 1]])
    valid = front[(front > 0.0) & (front < LIDAR_CUTOFF)]
    if valid.size == 0:
        return None
    return float(valid.min())


def _sector_min(lidar: np.ndarray, start: int, end: int) -> float | None:
    # [start:end) 구간 최소값
    seg = lidar[start:end]
    valid = seg[(seg > 0.0) & (seg < LIDAR_CUTOFF)]
    if valid.size == 0:
        return None
    return float(valid.min())


def _bbox_center_to_lidar_index(bbox_center_x: float, image_width: int) -> int:
    """
    bbox 중심 x(픽셀) -> 카메라 각도(-FOV/2..+FOV/2) -> LiDAR 인덱스(0..359)
    여기서는 LiDAR index 0이 정면, +각도는 오른쪽으로 가정합니다.
    """
    if image_width <= 0:
        return 0

    norm = (bbox_center_x / float(image_width)) - 0.5  # -0.5..+0.5
    angle_deg = norm * CAM_FOV_DEG                      # -30..+30 정도
    idx = int(round(angle_deg))                         # -30..+30
    idx = (idx + 360) % 360
    return idx


# ============================================================
# Main sim
# ============================================================
class TurtlebotFactorySim:
    def __init__(
        self,
        xml_path=None,
        use_yolo=False,
        yolo_weight_path=None,
        yolo_conf=0.5,
        command_queue=None,
        fps=60,
    ):
        script_dir = os.path.dirname(os.path.abspath(__file__))
        project_root = os.path.dirname(script_dir)

        if xml_path is None:
            xml_path = os.path.join(
                project_root, "asset", "robotis_tb3", "tb3_factory_cards.xml"
            )

        print(f"[Sim] Loading XML: {xml_path}")

        self.model = mj.MjModel.from_xml_path(xml_path)
        self.data = mj.MjData(self.model)
        self.viewer = MuJoCoViewer(self.model, self.data)

        self.latest_frame = None

        self.use_yolo = use_yolo
        self.detector = ObjectDetector(yolo_weight_path, conf=yolo_conf) if use_yolo else None
        self.yolo_window_name = "Robot YOLO View"

        if self.use_yolo:
            cv2.namedWindow(self.yolo_window_name, cv2.WINDOW_NORMAL)
            cv2.resizeWindow(self.yolo_window_name, 640, 480)

        self.command_queue = command_queue if command_queue else Queue()
        self.fps = fps
        self._running = False

        # XML 기준 로봇 body 이름
        self.robot_body_name = "base"

        # EMA용(라벨별 거리 안정화)
        self._dist_ema = {}  # label -> float

    # --------------------------------------------------------
    def step_simulation(self):
        t0 = self.data.time
        dt = 1.0 / self.fps
        while self.data.time - t0 < dt:
            self.viewer.step_simulation()

    def render(self):
        self.viewer.render_main(overlay_type="imu")
        self.viewer.render_robot()
        if hasattr(self.viewer, "capture_img"):
            self.latest_frame = self.viewer.capture_img()
        self.viewer.poll_events()

    # --------------------------------------------------------
    def _process_commands(self):
        """
        지금은 LLM 명령을 '탐색 타겟 지정' 정도로만 쓰는 걸 추천합니다.
        예: SEARCH_HEART 등. (원하시면 자연어도 매핑해드릴 수 있습니다.)
        """
        while not self.command_queue.empty():
            _ = self.command_queue.get()
            # 현재 버전은 '항상 탐색+접근' 자동 동작으로 둡니다.
            # 필요하면 여기서 target label을 state로 저장해서 특정 카드만 찾게 만들 수 있습니다.

    # --------------------------------------------------------
    def _pick_best_detection(self, det_dict: dict) -> tuple[str, dict] | tuple[None, None]:
        """
        det_dict: ObjectDetector.detect_dict 결과
          - label -> list[dict] (bbox/conf/...)
        가장 conf 높은 카드를 하나 선택
        """
        best_label = None
        best_item = None
        best_conf = -1.0

        for label, items in det_dict.items():
            if label not in CARD_BODY_MAP:
                continue
            if not isinstance(items, list):
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue
                bbox = item.get("bbox")
                if bbox is None:
                    continue

                conf = item.get("conf") or item.get("confidence") or item.get("score")
                try:
                    conf_val = float(conf) if conf is not None else 0.0
                except Exception:
                    conf_val = 0.0

                if conf_val > best_conf:
                    best_conf = conf_val
                    best_label = label
                    best_item = item

        if best_label is None:
            return None, None
        return best_label, best_item

    # --------------------------------------------------------
    def _ema_update(self, label: str, dist: float | None) -> float | None:
        if dist is None:
            # None이면 EMA 갱신하지 않고 None 반환(표시에서 -- 유지)
            return None
        prev = self._dist_ema.get(label)
        if prev is None:
            self._dist_ema[label] = dist
            return dist
        newv = (1.0 - DIST_EMA_ALPHA) * prev + DIST_EMA_ALPHA * dist
        self._dist_ema[label] = newv
        return newv

    # --------------------------------------------------------
    def yolo_detect_and_draw(self) -> tuple[dict, dict]:
        """
        returns:
          det_dict: YOLO 결과
          lidar_dist_map: label -> lidar_dist(EMA 적용)
        """
        det_dict = {}
        lidar_dist_map = {}

        if not self.use_yolo or self.latest_frame is None:
            return det_dict, lidar_dist_map

        img = self.latest_frame.copy()
        h, w = img.shape[:2]

        det_dict = self.detector.detect_dict(self.latest_frame)
        lidar = _get_lidar_array(self.data.sensordata)

        for label, items in det_dict.items():
            if label not in CARD_BODY_MAP:
                continue
            if not isinstance(items, list):
                continue

            for item in items:
                if not isinstance(item, dict):
                    continue

                bbox = item.get("bbox")
                if bbox is None or len(bbox) < 4:
                    continue

                conf = item.get("conf") or item.get("confidence") or item.get("score")
                try:
                    conf_val = float(conf) if conf is not None else None
                except Exception:
                    conf_val = None

                cx = 0.5 * (bbox[0] + bbox[2])
                idx = _bbox_center_to_lidar_index(cx, w)
                raw_dist = _sanitize_lidar_distance(float(lidar[idx]))
                smooth_dist = self._ema_update(label, raw_dist)
                lidar_dist_map[label] = smooth_dist

                world_dist = None
                if _HAS_WORLD_DISTANCE:
                    try:
                        world_dist = get_world_distance(self.data, self.robot_body_name, CARD_BODY_MAP[label])
                    except Exception:
                        world_dist = None

                draw_card_panel(img, bbox, label, conf_val, smooth_dist, world_dist=world_dist)

        cv2.imshow(self.yolo_window_name, img)
        return det_dict, lidar_dist_map

    # --------------------------------------------------------
    def _wall_follow_step(self):
        """
        카드가 안 보일 때: LiDAR 기반 wall-follow 탐색.
        """
        lidar = _get_lidar_array(self.data.sensordata)

        f = _front_min(lidar, fov_deg=10)
        l = _sector_min(lidar, 80, 100)
        r = _sector_min(lidar, 260, 280)

        # 기본값(None) 처리: 비었으면 "멀다"로 간주
        f = f if f is not None else LIDAR_CUTOFF
        l = l if l is not None else LIDAR_CUTOFF
        r = r if r is not None else LIDAR_CUTOFF

        # 앞 막히면 우회전으로 빠져나오기
        if f < FRONT_COLLISION_DIST:
            self.data.ctrl[:] = [TURN_SPEED, -TURN_SPEED]
            return

        # 왼쪽이 너무 비면(벽 멀면) 왼쪽으로 붙기
        if l > 1.0:
            self.data.ctrl[:] = [TURN_SPEED, FORWARD_SPEED]
            return

        # 기본: 직진
        self.data.ctrl[:] = [FORWARD_SPEED, FORWARD_SPEED]

    # --------------------------------------------------------
    def _approach_step(self, best_label: str, best_item: dict):
        """
        카드가 보일 때: bbox 중심으로 조향 + LiDAR 거리로 접근/정지.
        """
        if self.latest_frame is None:
            self.data.ctrl[:] = [0.0, 0.0]
            return

        img_h, img_w = self.latest_frame.shape[:2]
        bbox = best_item.get("bbox")
        if bbox is None or len(bbox) < 4:
            self.data.ctrl[:] = [0.0, 0.0]
            return

        cx = 0.5 * (bbox[0] + bbox[2])
        x_err = (cx / float(img_w)) - 0.5  # -0.5..+0.5 (중앙이면 0)

        lidar = _get_lidar_array(self.data.sensordata)

        # 전방 충돌 회피 우선
        fmin = _front_min(lidar, fov_deg=10)
        if fmin is not None and fmin < FRONT_COLLISION_DIST:
            self.data.ctrl[:] = [TURN_SPEED, -TURN_SPEED]
            return

        # 타겟 방향 ray 거리
        idx = _bbox_center_to_lidar_index(cx, img_w)
        raw = _sanitize_lidar_distance(float(lidar[idx]))
        dist = self._ema_update(best_label, raw)

        # 도착 조건: 타겟 ray 거리 or 전방 최소거리 기준
        if dist is not None and dist < STOP_DIST:
            self.data.ctrl[:] = [0.0, 0.0]
            return
        if fmin is not None and fmin < STOP_DIST:
            self.data.ctrl[:] = [0.0, 0.0]
            return

        # 조향: bbox가 왼쪽이면 좌회전 성분, 오른쪽이면 우회전 성분
        if abs(x_err) < STEER_DEADBAND:
            self.data.ctrl[:] = [FORWARD_SPEED, FORWARD_SPEED]
            return

        steer = np.clip(STEER_K * x_err, -0.8, 0.8)  # -0.8..+0.8
        left = FORWARD_SPEED * (1.0 - steer)
        right = FORWARD_SPEED * (1.0 + steer)

        # 안전: 너무 작은 값 방지
        left = float(np.clip(left, -8.0, 8.0))
        right = float(np.clip(right, -8.0, 8.0))

        self.data.ctrl[:] = [left, right]

    # --------------------------------------------------------
    def start(self):
        self._running = True
        print("[Sim] Start")

        try:
            while self._running and not self.viewer.should_close():
                self._process_commands()
                self.step_simulation()
                self.render()

                # YOLO 결과 + 패널
                det_dict = {}
                if self.use_yolo:
                    det_dict, _ = self.yolo_detect_and_draw()

                # 카드 선택
                best_label, best_item = self._pick_best_detection(det_dict)

                if best_label is None:
                    # 카드가 안 보이면: 탐색(벽 따라가기)
                    self._wall_follow_step()
                else:
                    # 카드가 보이면: bbox 방향 + LiDAR ray 거리로 접근
                    self._approach_step(best_label, best_item)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

        finally:
            self.close()

    def close(self):
        self._running = False
        if self.use_yolo:
            cv2.destroyWindow(self.yolo_window_name)
        self.viewer.terminate()
        print("[Sim] Terminated")
