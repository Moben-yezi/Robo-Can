# =========================  头文件  =========================
"""
Garbage-Sorting Arm (OpenMV H7) - tracked detection version
1. FOMO detects a single "garbage" class and draws a square ROI.
2. Each alignment decision uses up to 3 frames starting with a detection.
3. After 6 lost frames, the arm scans taught pose 1 once.
4. S0 commands stay within 2000..2500. After grabbing and releasing, the arm
   returns to the saved scan position and continues scanning.
"""
import image, time, ml, uos, gc, math, Kinematics
from pyb import Pin, Timer

z_grab  = 150    # 默认抓取识别高度；扫描触发后会按姿态使用动态高度。
Y_OFFSET = 10    # 抓取时 Y 轴手动右侧偏移，负数为左，根据实际抓取效果微调
X_OFFSET = 10    # 抓取时 X 轴手动补偿前方偏移，正数前移，根据实际抓取效果微调
TRACK_HOLD_MS = 5000
TRACK_SAMPLE_FRAMES = 3
PWM_ALIGN_STEP = 20
PWM_ALIGN_MOVE_MS = 200
PWM_ALIGN_PAUSE_MS = 400
S3_PWM_TO_MM = 0.25
S1_GRAB_LOWER_PWM = 70
S3_GRAB_ADJUST_PWM = 100  # 减小脉宽方向转动
# 抓取后回到姿态1，再依次调整 S3、S2、S3、S1。
POST_GRAB_S3_FIRST_PWM = 1600
POST_GRAB_S2_PWM = 1100
POST_GRAB_S3_SECOND_PWM = 1100
POST_GRAB_S1_PWM = 1700
DETECT_ENABLE_SETTLE_MS = 2000

# =========================  示教姿态扫描参数  =========================
# 姿态一.1 和一.2 共用 S1~S3；S0 超过 2100 时，S4 从 1500 切到 1400。
SCAN_POSES = (
    (1500, 1530, 1470, 1500),  # 姿态1
    # (1500, 1360, 1480, 1620),  # 姿态2（暂不使用，保留参考）
)

SCAN_S0_HOME = 1485
SCAN_S0_MAX = 1700
SCAN_S0_STEP = 15

SCAN_MOVE_MS = 80
SCAN_ENTER_MS = 1000
SCAN_POSE_CHANGE_MS = 700
SCAN_END_HOLD_MS = 3000
# SCAN_RETURN_PAUSE_MS = 1000  # 姿态2切换前停顿，暂不使用
SCAN_LOST_FRAMES = 6

# 扫描发现目标后，切回 Kinematics 坐标控制时使用的近似半径。
SCAN_TRACK_RADII = (166,)  # 姿态1
# 姿态2半径：143（暂不使用）

# 扫描姿态切入视觉对准时的高度。
SCAN_Z_GRAB_BY_POSE = (120,)  # 姿态1
# 姿态2高度：165（暂不使用）

# 每个扫描姿态对应的 FOMO 后处理阈值：(min_confidence, area_threshold, pixels_threshold)。
SCAN_DETECTION_PARAMS = (
    (0.4, 2, 2),  # 姿态1
    # (0.5, 1, 1),  # 姿态2（暂不使用）
)

# =========================  主类  =========================
class GarbageSortingArm:
    # ----------------------------------------------------------
    # 1. 模型加载（FOMO）
    # ----------------------------------------------------------
    net   = None
    labels= None
    min_confidence = 0.45     # 最低置信度阈值
    area_threshold = 2
    pixels_threshold = 2

    try:
        net = ml.Model("trash.tflite",
                       load_to_fb=uos.stat('trash.tflite')[6] > (gc.mem_free() - 64*1024))
    except Exception as e:
        raise Exception('Failed to load "trash.tflite". ' + str(e))

    try:
        labels = [l.rstrip('\n') for l in open("trash.txt")]
    except Exception as e:
        raise Exception('Failed to load "trash.txt". ' + str(e))

    threshold_list = [(int(min_confidence*255), 255)]

    @staticmethod
    def fomo_post(model, inputs, outputs):
        ob, oh, ow, oc = model.output_shape[0]
        x_scale = inputs[0].roi[2] / ow
        y_scale = inputs[0].roi[3] / oh
        scale   = min(x_scale, y_scale)
        x_off   = ((inputs[0].roi[2] - ow*scale)/2) + inputs[0].roi[0]
        y_off   = ((inputs[0].roi[3] - oh*scale)/2) + inputs[0].roi[1]

        results = [[] for _ in range(oc)]
        for c in range(oc):
            heat = image.Image(outputs[0][0, :, :, c]*255)
            for b in heat.find_blobs(GarbageSortingArm.threshold_list,
                                     x_stride=1, y_stride=1,
                                     area_threshold=GarbageSortingArm.area_threshold,
                                     pixels_threshold=GarbageSortingArm.pixels_threshold):
                x,y,w,h = b.rect()
                score = heat.get_statistics(thresholds=GarbageSortingArm.threshold_list,
                                            roi=b.rect()).l_mean()/255.0
                x = int(x*scale + x_off)
                y = int(y*scale + y_off)
                w = int(w*scale)
                h = int(h*scale)
                results[c].append((x, y, w, h, score))
        return results

    colors = [(255,0,0),(0,255,0),(255,255,0),(0,0,255),
              (255,0,255),(0,255,255),(255,255,255)]

    # ----------------------------------------------------------
    # 2. LED 补光灯控制
    # ----------------------------------------------------------
    tim = Timer(4, freq=1000)
    led_dac = tim.channel(1, Timer.PWM, pin=Pin("P7"), pulse_width_percent=0)

    # ----------------------------------------------------------
    # 3. 业务常数
    # ----------------------------------------------------------
    place_id_map = {"garbage": 1}

    # 蓝色回收盒的大致坐标；需按现场摆放位置微调。
    coarse_pos = {
        "garbage": (70, 120)
    }

    color_th = {
        "red"  : [(0, 100,  20, 127,   0, 127)],
        "green": [(0, 49, -4, -44, 98, -68)],
        "blue" : [(0, 100, -128, 127,-128, -15)]
    }

    color_id = {"red": 1, "green": 2, "blue": 3}

    # ----------------------------------------------------------
    # 4. 状态机变量
    # ----------------------------------------------------------
    stage        = 0      # 0:检测+对准  1:抓取
    target_rect  = None
    target_class = None

    move_x = 130
    move_y = 0
    mid_block_cnt = 0
    move_status   = 0

    IMG_W = 160
    IMG_H = 120
    MID_X = IMG_W // 2
    MID_Y = IMG_H // 2

    # ---------- 爪子控制 ----------
    def clamp(self):
        """闭合机械爪（抓取物块）；实测本机闭合时脉冲宽度为1200。"""
        self.kin.send_str("{#005P1200T1000!}")

    def loosen(self):
        """张开机械爪（释放物块）；本机张开指令脉冲宽度为1500。"""
        self.kin.send_str("{#005P1600T1000!}")

    # ==========================================================
    # 初始化
    # ==========================================================
    def init_camera(self):
        global sensor
        import sensor
        sensor.reset()
        sensor.set_pixformat(sensor.RGB565)
        sensor.set_framesize(sensor.QQVGA)
        sensor.skip_frames(n=2000)
        sensor.set_auto_gain(False)
        sensor.set_auto_whitebal(False)
        time.sleep_ms(1500)

    def init(self, img_angerr=1):
        self.kin = Kinematics.Kin(img_angerr, x_ang=-650)
        self.reset_scan_task()
        self.led_dac.pulse_width_percent(20)

        self.loosen()
        time.sleep_ms(1500)

        self.send_scan_pose(SCAN_S0_HOME, SCAN_POSES[0], SCAN_ENTER_MS)
        time.sleep_ms(SCAN_ENTER_MS)
        self.refresh_scan_images(DETECT_ENABLE_SETTLE_MS)

    def refresh_scan_images(self, duration_ms):
        """等待姿态稳定时持续取图，不进行目标识别。"""
        start = time.ticks_ms()
        while time.ticks_diff(time.ticks_ms(), start) < duration_ms:
            sensor.snapshot()

    # ==========================================================
    # 扫描工具函数
    # ==========================================================
    def reset_scan_task(self):
        """初始化姿态1持续扫描任务状态。"""
        self.scan_active = False
        self.scan_pose_index = 0
        self.scan_base_pwm = SCAN_S0_HOME
        self.scan_phase = 0
        self.scan_hold_started = None
        self.scan_hold_duration_ms = 0
        self.scan_wait_started = None
        self.scan_wait_duration_ms = 2000
        self.scan_lost_frames = 0
        self.scan_last_pose_index = 0
        self.scan_last_base_pwm = SCAN_S0_HOME
        self.scan_last_phase = 0
        self.scan_resume_pose_index = 0
        self.scan_resume_base_pwm = SCAN_S0_HOME
        self.scan_resume_phase = 0
        self.scan_resume_pending = False
        self.detect_enabled = False
        self.reset_target_tracking()
        self.active_z_grab = z_grab
        self.align_s0_pwm = SCAN_S0_HOME
        self.align_s3_pwm = SCAN_POSES[0][2]
        self.align_radius = SCAN_TRACK_RADII[0]

    def get_scan_z_grab(self):
        """返回当前扫描姿态对应的视觉对准高度。"""
        pose_index = self.scan_resume_pose_index
        if 0 <= pose_index < len(SCAN_Z_GRAB_BY_POSE):
            return SCAN_Z_GRAB_BY_POSE[pose_index]
        return z_grab

    def get_active_z_grab(self):
        """返回当前对准/抓取流程应沿用的高度。"""
        return getattr(self, "active_z_grab", z_grab)

    def reset_target_tracking(self):
        self.track_cx = None
        self.track_cy = None
        self.track_side = None
        self.locked_cx = None
        self.sample_count = 0
        self.target_seen_at = None
        self.target_rect = None

    # def is_pwm_tracking_pose(self):
    #     """姿态2使用直接 PWM 视觉对准，姿态1保持原 Kinematics 对准。"""
    #     return self.scan_resume_pending and self.scan_resume_pose_index == 1

    def get_scan_detection_params(self):
        """返回当前扫描/对准姿态对应的 FOMO 后处理阈值。"""
        if self.scan_resume_pending:
            pose_index = self.scan_resume_pose_index
        else:
            pose_index = self.scan_pose_index

        if 0 <= pose_index < len(SCAN_DETECTION_PARAMS):
            return SCAN_DETECTION_PARAMS[pose_index]
        return SCAN_DETECTION_PARAMS[0]

    def apply_scan_detection_params(self):
        min_confidence, area_threshold, pixels_threshold = self.get_scan_detection_params()
        GarbageSortingArm.min_confidence = min_confidence
        GarbageSortingArm.area_threshold = area_threshold
        GarbageSortingArm.pixels_threshold = pixels_threshold
        GarbageSortingArm.threshold_list = [(int(min_confidence * 255), 255)]

    def send_scan_pose(self, base_pwm, pose, move_time):
        """发送 S0~S4 扫描姿态；S5 夹爪不参与扫描。"""
        if not self.s0_in_scan_range(base_pwm):
            raise ValueError("S0 scan command outside 1485..1700")
        s1, s2, s3, s4 = pose
        if base_pwm - self.kin.x_ang > 2100:
            s4 = 1620
        cmd = ("{{#000P{:0>4d}T{:0>4d}!"
               "#001P{:0>4d}T{:0>4d}!"
               "#002P{:0>4d}T{:0>4d}!"
               "#003P{:0>4d}T{:0>4d}!"
               "#004P{:0>4d}T{:0>4d}!}}\n").format(
                   int(base_pwm), int(move_time),
                   int(s1), int(move_time),
                   int(s2), int(move_time),
                   int(s3), int(move_time),
                   int(s4), int(move_time))
        self.kin.send_str(cmd)

    def s0_in_scan_range(self, pwm):
        return SCAN_S0_HOME <= pwm <= SCAN_S0_MAX

    def ik_s0_in_scan_range(self, x, y, z):
        """检查 Kin.move 将发送的 S0；逆解失败时它不会发送指令。"""
        ret, angles = self.kin.analy({'x': x, 'y': y, 'z': z,
                                      'roll': 0, 'pitch': -90, 'yaw': 0})
        if ret != 0:
            return True
        pwm = int(1500 + self.kin.x_ang + angles[0] * 2000 / 270)
        return self.s0_in_scan_range(pwm)

    def abandon_out_of_range_target(self):
        """恢复扫描中断点，静默跨过 100 PWM，再观察图像 2 秒。"""
        pose_index = self.scan_resume_pose_index
        base_pwm = self.scan_resume_base_pwm
        phase = self.scan_resume_phase
        pose = SCAN_POSES[pose_index]

        self.detect_enabled = False
        self.scan_active = False
        self.stage = 0
        self.reset_target_tracking()

        self.send_scan_pose(base_pwm, pose, SCAN_POSE_CHANGE_MS)
        self.refresh_scan_images(SCAN_POSE_CHANGE_MS + 100)

        remaining = 100
        while remaining > 0:
            if phase == 0:
                distance = min(SCAN_S0_STEP, remaining, SCAN_S0_MAX - base_pwm)
                if distance == 0:
                    phase = 1
                    continue
                base_pwm += distance
            else:
                distance = min(SCAN_S0_STEP, remaining, base_pwm - SCAN_S0_HOME)
                if distance == 0:
                    phase = 0
                    continue
                base_pwm -= distance
            self.send_scan_pose(base_pwm, pose, SCAN_MOVE_MS)
            self.refresh_scan_images(SCAN_MOVE_MS)
            remaining -= distance
            if base_pwm == SCAN_S0_MAX:
                phase = 1
            elif base_pwm == SCAN_S0_HOME:
                phase = 0

        self.scan_pose_index = pose_index
        self.scan_base_pwm = base_pwm
        self.scan_phase = phase
        self.scan_last_pose_index = pose_index
        self.scan_last_base_pwm = base_pwm
        self.scan_last_phase = phase
        self.scan_hold_started = None
        self.scan_resume_pending = False
        self.scan_lost_frames = SCAN_LOST_FRAMES
        self.scan_active = True
        self.detect_enabled = True
        self.scan_wait_started = time.ticks_ms()
        self.scan_wait_duration_ms = 2000
        print("Out-of-range target skipped; observing for 2 seconds.")

    def scan_one_pose_once_step(self):
        """
        执行一次扫描步进。

        姿态1在 1485 和 1700 之间持续往返，两端各停 3 秒并继续识别。
        """
        if self.scan_wait_started is not None:
            if time.ticks_diff(time.ticks_ms(), self.scan_wait_started) < self.scan_wait_duration_ms:
                return
            self.scan_wait_started = None

        if not self.scan_active:
            self.scan_active = True
            self.detect_enabled = True
            print("Pose 1 scan started.")
            return

        if self.scan_hold_started is not None:
            if time.ticks_diff(time.ticks_ms(), self.scan_hold_started) < self.scan_hold_duration_ms:
                return
            self.scan_hold_started = None

        old_base_pwm = self.scan_base_pwm
        if self.scan_phase == 0:
            self.scan_base_pwm = min(SCAN_S0_MAX, self.scan_base_pwm + SCAN_S0_STEP)
        else:
            self.scan_base_pwm = max(SCAN_S0_HOME, self.scan_base_pwm - SCAN_S0_STEP)

        self.scan_last_pose_index = self.scan_pose_index
        self.scan_last_base_pwm = self.scan_base_pwm
        self.send_scan_pose(self.scan_base_pwm, SCAN_POSES[self.scan_pose_index], SCAN_MOVE_MS)
        if (old_base_pwm - self.kin.x_ang <= 2100) != (self.scan_base_pwm - self.kin.x_ang <= 2100):
            self.scan_wait_started = time.ticks_ms()
            self.scan_wait_duration_ms = SCAN_MOVE_MS + 2000

        if self.scan_phase == 0 and self.scan_base_pwm == SCAN_S0_MAX:
            self.scan_phase = 1
            self.scan_hold_started = time.ticks_ms()
            self.scan_hold_duration_ms = SCAN_MOVE_MS + SCAN_END_HOLD_MS
        elif self.scan_phase == 1 and self.scan_base_pwm == SCAN_S0_HOME:
            self.scan_phase = 0
            self.scan_hold_started = time.ticks_ms()
            self.scan_hold_duration_ms = SCAN_MOVE_MS + SCAN_END_HOLD_MS
            # 姿态2切换流程暂不使用，保留参考：
            # time.sleep_ms(SCAN_RETURN_PAUSE_MS)
            # self.scan_pose_index = 1
            # self.scan_phase = 0
            # self.send_scan_pose(SCAN_S0_HOME, SCAN_POSES[1], SCAN_POSE_CHANGE_MS)
            # time.sleep_ms(SCAN_POSE_CHANGE_MS)
            # self.refresh_scan_images(DETECT_ENABLE_SETTLE_MS)
            # self.scan_last_pose_index = 1
            # self.scan_last_base_pwm = SCAN_S0_HOME
            # self.scan_last_phase = 0
            # self.detect_enabled = True
            # print("Pose 2 scan started.")
            print("Pose 1 scan reversing at S0=1485.")
        self.scan_last_phase = self.scan_phase

    def save_scan_resume_cursor(self):
        """保存扫描中断点，供放弃目标或识别丢失后恢复。"""
        self.scan_resume_pose_index = self.scan_last_pose_index
        self.scan_resume_base_pwm = self.scan_last_base_pwm
        self.scan_resume_phase = self.scan_last_phase
        self.scan_resume_pending = True

    def pause_scan_on_detection(self):
        """扫描中识别到目标时，先暂停扫描并保存中断点。"""
        if not self.scan_active:
            return

        if not self.scan_resume_pending:
            self.save_scan_resume_cursor()

        self.scan_active = False
        self.scan_wait_started = None
        self.scan_lost_frames = 0
        print("Scan paused on detection.")

    def handoff_scan_to_tracking(self):
        """
        扫描姿态发现目标后，进入视觉对准。
        姿态1保持示教 PWM 姿态，对准完成后抓取阶段才切换坐标控制。
        """
        if not self.scan_resume_pending:
            self.save_scan_resume_cursor()

        pose_index = self.scan_resume_pose_index
        base_pwm = self.scan_resume_base_pwm
        angle_deg = (base_pwm - self.kin.x_ang - 1500) * 270.0 / 2000.0
        angle_rad = angle_deg * math.pi / 180.0
        radius = SCAN_TRACK_RADII[pose_index]
        self.active_z_grab = self.get_scan_z_grab()

        self.move_x = radius * math.cos(angle_rad)
        self.move_y = -radius * math.sin(angle_rad)
        self.align_s0_pwm = base_pwm
        self.align_s3_pwm = SCAN_POSES[pose_index][2]
        self.align_radius = radius

        time.sleep_ms(1100)
        self.scan_active = False
        self.scan_lost_frames = 0
        self.reset_target_tracking()
        # 姿态切换完成后，留出时间获取新画面的检测结果。
        self.target_seen_at = time.ticks_ms()
        return True

    def update_tracking_xy_from_pwm(self):
        angle_deg = (self.align_s0_pwm - self.kin.x_ang - 1500) * 270.0 / 2000.0
        angle_rad = angle_deg * math.pi / 180.0
        self.move_x = self.align_radius * math.cos(angle_rad)
        self.move_y = -self.align_radius * math.sin(angle_rad)

    def send_pwm_alignment_pose(self):
        cmd = ("{{#000P{:0>4d}T{:0>4d}!"
               "#003P{:0>4d}T{:0>4d}!}}\n").format(
                   int(self.align_s0_pwm), PWM_ALIGN_MOVE_MS,
                   int(self.align_s3_pwm), PWM_ALIGN_MOVE_MS)
        self.kin.send_str(cmd)

    def resume_interrupted_scan(self):
        """识别丢失后回到被打断的示教姿态和 S0 位置继续扫描。"""
        pose = SCAN_POSES[self.scan_resume_pose_index]
        self.send_scan_pose(self.scan_resume_base_pwm, pose, SCAN_POSE_CHANGE_MS)
        time.sleep_ms(SCAN_POSE_CHANGE_MS + 100)

        self.scan_pose_index = self.scan_resume_pose_index
        self.scan_base_pwm = self.scan_resume_base_pwm
        self.scan_phase = self.scan_resume_phase
        self.scan_hold_started = None
        self.scan_wait_started = None
        self.scan_active = True
        self.scan_resume_pending = False
        self.scan_lost_frames = SCAN_LOST_FRAMES
        self.reset_target_tracking()

    # ==========================================================
    # 视觉工具函数
    # ==========================================================
    def detect_and_square(self, img):
        """
        每轮从首次有效检测开始取三帧；漏检帧不参与中心平滑。
        """
        self.apply_scan_detection_params()
        detections = self.net.predict([img], callback=self.fomo_post)

        priority = ["garbage"]
        chosen = None
        for lbl in priority:
            cls_id = self.labels.index(lbl) if lbl in self.labels else -1
            if cls_id < 0:
                continue
            det_list = detections[cls_id]
            if det_list:
                best = max(det_list, key=lambda d: d[4])
                x, y, w, h, score = best
                chosen = (x, y, w, h, lbl, score)
                break

        if chosen is None:
            return None

        cx = chosen[0] + chosen[2]//2
        cy = chosen[1] + chosen[3]//2
        if self.sample_count < TRACK_SAMPLE_FRAMES:
            if self.track_cx is None:
                self.track_cx = cx
                self.track_cy = cy
            else:
                self.track_cx = (2*self.track_cx + cx)/3
                self.track_cy = (2*self.track_cy + cy)/3
            self.sample_count += 1
            if self.track_side is None:
                self.track_side = min(max(chosen[2], chosen[3]) + 10,
                                      self.IMG_W, self.IMG_H)
            if self.sample_count == TRACK_SAMPLE_FRAMES and self.locked_cx is None:
                self.locked_cx = self.track_cx
        self.target_seen_at = time.ticks_ms()

        side = self.track_side
        x = max(0, min(self.IMG_W - side, int(cx - side//2)))
        y = max(0, min(self.IMG_H - side, int(cy - side//2)))
        self.target_rect = (x, y, side, side)

        img.draw_rectangle((x, y, side, side), color=(0, 255, 0))
        img.draw_string(x, y-10, "{}:{:.2f}".format(chosen[4], chosen[5]),
                        color=self.colors[self.labels.index(chosen[4]) % len(self.colors)], scale=2)
        return chosen[4], chosen[5]

    def find_color_blob(self, img, color_name):
        """寻找指定颜色的色块（用于放置区对准）"""
        blobs = img.find_blobs(self.color_th[color_name], pixels_threshold=150)
        if not blobs:
            return None
        blob = max(blobs, key=lambda b: b.pixels())
        img.draw_rectangle(blob.rect(), color=(255, 255, 255))
        img.draw_cross(blob.cx(), blob.cy(), color=(255, 255, 255))
        return blob

    # ==========================================================
    # 主循环
    # ==========================================================
    def run(self, cx=0, cy=0, cz=6):
        img = sensor.snapshot()

        # ---------- stage 0：检测 + 扫描 + 正方形框选 + 对准 ----------
        if self.stage == 0:
            label_score = None
            if self.detect_enabled:
                label_score = self.detect_and_square(img)
            if label_score:
                self.scan_lost_frames = 0
                label, score = label_score

                if label in self.place_id_map:
                    if self.scan_active:
                        self.pause_scan_on_detection()
                        self.handoff_scan_to_tracking()
                        return

                    if self.sample_count < TRACK_SAMPLE_FRAMES:
                        return

                    cx_sq = self.track_cx
                    cy_sq = self.track_cy

                    changed = False
                    if abs(cx_sq - self.MID_X) > 15:
                        self.align_s0_pwm += -PWM_ALIGN_STEP if cx_sq > self.MID_X else PWM_ALIGN_STEP
                        changed = True
                    if abs(cy_sq - self.MID_Y) > 15:
                        if cy_sq < self.MID_Y:
                            self.align_s3_pwm -= PWM_ALIGN_STEP
                            self.align_radius += PWM_ALIGN_STEP * S3_PWM_TO_MM
                        else:
                            self.align_s3_pwm += PWM_ALIGN_STEP
                            self.align_radius -= PWM_ALIGN_STEP * S3_PWM_TO_MM
                        changed = True

                    if changed:
                        if not self.s0_in_scan_range(self.align_s0_pwm):
                            self.abandon_out_of_range_target()
                            return
                        self.update_tracking_xy_from_pwm()
                        self.send_pwm_alignment_pose()
                        self.refresh_scan_images(PWM_ALIGN_MOVE_MS + PWM_ALIGN_PAUSE_MS)
                        self.track_cx = None
                        self.track_cy = None
                        self.sample_count = 0
                        self.target_seen_at = time.ticks_ms()
                        return

                    self.target_class = label
                    self.stage = 1
                    self.move_status = 0
                    print("Aligned after 3 frames! Grab target:", label)
            else:
                self.sample_count = 0
                if self.scan_resume_pending and not self.scan_active:
                    if (self.target_seen_at is not None and
                            time.ticks_diff(time.ticks_ms(), self.target_seen_at) < TRACK_HOLD_MS):
                        if self.target_rect is not None:
                            color = (0, 255, 0) if self.locked_cx is not None else (255, 255, 0)
                            img.draw_rectangle(self.target_rect, color=color)
                        return
                    self.resume_interrupted_scan()
                    return
                self.scan_lost_frames += 1

                if self.scan_lost_frames >= SCAN_LOST_FRAMES:
                    if self.scan_resume_pending and not self.scan_active:
                        self.resume_interrupted_scan()
                    else:
                        self.scan_one_pose_once_step()

        # ---------- stage 1：抓取 ----------
        if self.stage == 1:
            if self.move_status == 0:
                l = math.sqrt(self.move_y**2 + self.move_x**2)
                sin = self.move_x / l if l != 0 else 0
                cos = self.move_y / l if l != 0 else 0
                # 按发现目标时保存的扫描 S0 选择抓取延伸量。
                grab_reach = 55 if self.scan_resume_base_pwm - self.kin.x_ang <= 2100 else 65
                self.move_y = (l + grab_reach + cy) * cos + Y_OFFSET
                self.move_x = (l + grab_reach + cx) * sin + X_OFFSET

                if not self.ik_s0_in_scan_range(
                        self.move_x, -self.move_y, self.get_active_z_grab()) or not self.ik_s0_in_scan_range(
                        self.move_x, -self.move_y, -55 + cz):
                    self.abandon_out_of_range_target()
                    return

                ret, angles = self.kin.analy({'x': self.move_x, 'y': -self.move_y,
                                               'z': -55 + cz, 'roll': 0,
                                               'pitch': -90, 'yaw': 0})
                if ret != 0:
                    self.abandon_out_of_range_target()
                    return
                s1_lower_pwm = int(1500 + angles[1] * 2000 / 270) + S1_GRAB_LOWER_PWM
                s3_adjust_pwm = int(1500 + angles[4] * 2000 / 270) - S3_GRAB_ADJUST_PWM

                self.loosen()
                time.sleep_ms(1500)
                self.kin.move(self.move_x, -self.move_y, self.get_active_z_grab(), 1000)
                time.sleep_ms(1500)

                self.kin.move(self.move_x, -self.move_y, -55 + cz, 1000)
                time.sleep_ms(1500)  # 运动 1 秒，到位后再等 2 秒

                self.kin.send_str("{{#003P{:0>4d}T1000!}}".format(s3_adjust_pwm))
                time.sleep_ms(1500)  # 运动 1 秒，到位后再等 2 秒

                self.kin.send_str("{{#001P{:0>4d}T1000!}}".format(s1_lower_pwm))
                time.sleep_ms(1500)  # 运动 1 秒，到位后再等 2 秒

                self.clamp()
                time.sleep_ms(1500)  # 夹爪闭合 1 秒，完成后再等 2 秒

                self.send_scan_pose(SCAN_S0_HOME, SCAN_POSES[0], 1000)
                time.sleep_ms(1000)
                self.kin.send_str("{{#003P{:0>4d}T1000!}}".format(POST_GRAB_S3_FIRST_PWM))
                time.sleep_ms(1000)  # 运动 1 秒，到位后再停 1 秒
                self.kin.send_str("{{#002P{:0>4d}T1000!}}".format(POST_GRAB_S2_PWM))
                time.sleep_ms(1000)
                self.kin.send_str("{{#003P{:0>4d}T1000!}}".format(POST_GRAB_S3_SECOND_PWM))
                time.sleep_ms(1000)
                self.kin.send_str("{{#001P{:0>4d}T1000!}}".format(POST_GRAB_S1_PWM))
                time.sleep_ms(1000)
                self.loosen()
                time.sleep_ms(1000)
                self.kin.send_str("{{#001P{:0>4d}T1000!}}".format(SCAN_POSES[0][0]))
                time.sleep_ms(1000)
                self.kin.send_str("{{#003P{:0>4d}T1000!}}".format(POST_GRAB_S3_FIRST_PWM))
                time.sleep_ms(1000)
                self.kin.send_str("{{#002P{:0>4d}T1000!}}".format(SCAN_POSES[0][1]))
                time.sleep_ms(1000)
                self.kin.send_str("{{#003P{:0>4d}T1000!}}".format(SCAN_POSES[0][2]))
                time.sleep_ms(1000)
                self.send_scan_pose(self.scan_resume_base_pwm, SCAN_POSES[0], 1000)
                self.refresh_scan_images(1000)

                self.stage = 0
                self.move_status = 0
                self.scan_pose_index = self.scan_resume_pose_index
                self.scan_base_pwm = self.scan_resume_base_pwm
                self.scan_phase = self.scan_resume_phase
                self.scan_last_pose_index = self.scan_pose_index
                self.scan_last_base_pwm = self.scan_base_pwm
                self.scan_last_phase = self.scan_phase
                self.scan_hold_started = None
                return_at = time.ticks_ms()
                if self.scan_base_pwm == SCAN_S0_HOME or self.scan_base_pwm == SCAN_S0_MAX:
                    self.scan_hold_started = return_at
                    self.scan_hold_duration_ms = SCAN_END_HOLD_MS
                self.scan_wait_started = return_at
                self.scan_wait_duration_ms = 2000
                self.scan_resume_pending = False
                self.scan_lost_frames = SCAN_LOST_FRAMES
                self.scan_active = True
                self.detect_enabled = True
                self.reset_target_tracking()
                print("Target released; resumed scan.")
                return


# =========================  程序入口  =========================
def write_boot_status(status):
    print(status)
    try:
        with open("boot_status.txt", "w") as file:
            file.write(status + "\n")
        uos.sync()
    except OSError as exc:
        print("Boot status log error:", exc)


def main():
    write_boot_status("STARTING_CAMERA")
    app = GarbageSortingArm()
    last_error = None
    while True:
        try:
            app.init_camera()
            break
        except (RuntimeError, OSError) as exc:
            error = "CAMERA_RETRY: " + str(exc)
            if error != last_error:
                write_boot_status(error)
                last_error = error
            time.sleep_ms(2000)

    try:
        app.init()
        while not app.detect_enabled:
            app.run(0, 0, 0)
        write_boot_status("SCANNING S0_START={} RANGE={}..{}".format(
            SCAN_S0_HOME, SCAN_S0_HOME, SCAN_S0_MAX))
        while True:
            app.run(0, 0, 0)
    except Exception as exc:
        write_boot_status("STOPPED: " + str(exc))
        raise


if __name__ == "__main__":
    main()
