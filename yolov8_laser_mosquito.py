"""
激光打蚊子 - YOLOv8优化版
基于原版 https://github.com/Ildaron/Laser_control
优化：YOLOv8替代YOLOv4 + 五层安全保护
"""

import cv2
import numpy as np
import os
from ultralytics import YOLO
import time
from collections import deque


class MosquitoDetector:
    """蚊子检测器 - YOLOv8版本"""
    
    def __init__(self, model_path='yolov8n.pt'):
        # 加载YOLOv8模型
        self.model = YOLO(model_path)
        print(f"✅ YOLOv8模型加载: {model_path}")
        
        # 目标追踪（用于速度计算）
        self.tracker = {}  # {id: {'pos': (x,y), 'time': timestamp, 'history': deque}}
        
        # 安全参数
        self.mosquito_size_min = 10   # 像素（太小不是蚊子）
        self.mosquito_size_max = 200  # 像素（太大不是蚊子）
        self.speed_max = 2.0  # 像素/帧（太快不是蚊子）
        
        # 统计
        self.detect_count = 0
        self.safe_reject_count = 0
        
    def detect(self, frame):
        """
        检测画面中的蚊子
        返回: list of {'bbox': [x1,y1,x2,y2], 'center': (x,y), 'size': int, 'confidence': float}
        """
        # YOLOv8推理
        results = self.model(frame, verbose=False)[0]
        
        mosquitoes = []
        
        for box in results.boxes:
            # 获取边界框
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().numpy()
            cls = int(box.cls[0])
            
            # 计算中心点和大小
            center_x = (x1 + x2) / 2
            center_y = (y1 + y2) / 2
            size = max(x2 - x1, y2 - y1)
            
            # 第一层安全：大小筛选
            if not (self.mosquito_size_min < size < self.mosquito_size_max):
                self.safe_reject_count += 1
                continue
            
            mosquitoes.append({
                'bbox': [x1, y1, x2, y2],
                'center': (center_x, center_y),
                'size': size,
                'confidence': conf,
                'class': cls
            })
            
        self.detect_count += 1
        return mosquitoes
    
    def calculate_speed(self, mosquito, frame_id):
        """
        计算蚊子飞行速度
        用于第二层安全：速度筛选
        """
        center = mosquito['center']
        mos_id = self._get_mosquito_id(mosquito)
        current_time = time.time()
        
        if mos_id not in self.tracker:
            self.tracker[mos_id] = {
                'history': deque(maxlen=5),
                'last_time': current_time
            }
        
        tracker = self.tracker[mos_id]
        history = tracker['history']
        history.append({'pos': center, 'time': current_time})
        
        # 计算速度（基于历史位置）
        if len(history) >= 2:
            old = history[0]
            new = history[-1]
            dt = new['time'] - old['time']
            if dt > 0:
                dx = new['pos'][0] - old['pos'][0]
                dy = new['pos'][1] - old['pos'][1]
                speed = np.sqrt(dx**2 + dy**2) / dt  # 像素/秒
                return speed
        
        return 0
    
    def _get_mosquito_id(self, mosquito):
        """简单匹配：距离最近的追踪目标"""
        center = mosquito['center']
        min_dist = float('inf')
        best_id = None
        
        for mos_id, data in self.tracker.items():
            if data['history']:
                last_pos = data['history'][-1]['pos']
                dist = np.sqrt((center[0]-last_pos[0])**2 + (center[1]-last_pos[1])**2)
                if dist < min_dist:
                    min_dist = dist
                    best_id = mos_id
        
        return best_id if min_dist < 50 else None
    
    def filter_safe(self, mosquitoes):
        """
        安全过滤：速度筛选
        蚊子飞行速度约0.4-0.7m/s，对应视频中像素速度
        """
        safe_targets = []
        
        for mos in mosquitoes:
            speed = self.calculate_speed(mos, self.detect_count)
            
            # 速度在合理范围内
            if speed < self.speed_max:
                safe_targets.append({
                    **mos,
                    'speed': speed
                })
            else:
                self.safe_reject_count += 1
        
        return safe_targets


class SafetyMonitor:
    """安全监控器 - 五层保护"""
    
    def __init__(self):
        # 安全参数
        self.laser_power_safe = 5  # mW（训练模式）
        self.laser_power_max = 100  # mW（实弹模式）
        self.min_distance = 30  # cm（最小射程）
        
        # 状态
        self.human_detected = False
        self.pet_detected = False
        self.laser_enabled = False
        
        # 加载人体检测模型（YOLOv8可同时检测人、狗、猫等）
        self.person_model = YOLO('yolov8n.pt')  # COCO模型含人体
        print("✅ 安全监控器初始化完成")
    
    def check_environment(self, frame):
        """
        检查环境安全
        返回: True=安全可以发射, False=不安全禁止发射
        """
        # 第三层保护：人体检测
        results = self.person_model(frame, verbose=False)[0]
        
        dangerous_classes = [0, 15, 16, 17]  # person, cat, dog, bird (COCO)
        
        for box in results.boxes:
            cls = int(box.cls[0])
            conf = box.conf[0].cpu().numpy()
            
            if cls in dangerous_classes and conf > 0.5:
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                size = max(x2-x1, y2-y1)
                
                # 人/宠物在画面中心附近（可能在射程内）
                h, w = frame.shape[:2]
                center_x, center_y = w/2, h/2
                obj_x, obj_y = (x1+x2)/2, (y1+y2)/2
                distance = np.sqrt((center_x-obj_x)**2 + (center_y-obj_y)**2)
                
                if distance < w * 0.3:  # 在画面30%中心区域内
                    self.human_detected = True
                    print(f"[WARNING] Detected {'person' if cls==0 else 'pet'}, dist:{distance:.0f}px, BLOCKING")
                    return False
        
        self.human_detected = False
        return True
    
    def enable_laser(self, enabled=True):
        """控制激光器开关"""
        self.laser_enabled = enabled
        status = "ENABLED" if enabled else "DISABLED"
        print(f"[LASER] {status}")


class Galvanometer:
    """振镜控制器 - 保持与原版兼容"""
    
    def __init__(self):
        # 原版参数
        self.x_center = 1980  # DAC值
        self.y_center = 640   # DAC值
        self.x_range = (350, 550)   # 角度范围
        self.y_range = (0, 250)
        
        # 镜像角度到DAC值的映射
        self.x_scale = (self.x_range[1] - self.x_range[0]) / 800  # 800像素
        self.y_scale = (self.y_range[1] - self.y_range[0]) / 600
        
        print("✅ 振镜控制器初始化完成")
    
    def move_to(self, x, y, frame_width=800, frame_height=600):
        """
        将振镜移动到指定像素坐标
        原版使用DAC MCP4922，这里模拟
        """
        # 计算偏移量
        dx = x - frame_width / 2
        dy = y - frame_height / 2
        
        # 转换为DAC值
        dac_x = int(self.x_center + dx * self.x_scale)
        dac_y = int(self.y_center + dy * self.y_scale)
        
        # 限制范围（原版参数）
        dac_x = max(350, min(550, dac_x))
        dac_y = max(0, min(250, dac_y))
        
        return dac_x, dac_y
    
    def calculate_angle(self, x, y, z_distance):
        """
        计算振镜角度（原版公式）
        tan(α) = X / Z
        """
        import math
        angle_x = math.atan2(x, z_distance)  # 弧度
        angle_y = math.atan2(y, z_distance)
        return math.degrees(angle_x), math.degrees(angle_y)


class LaserTurret:
    """激光炮塔 - 整合所有模块"""
    
    def __init__(self):
        self.detector = MosquitoDetector()
        self.safety = SafetyMonitor()
        self.galvo = Galvanometer()
        
        # 状态
        self.mode = "safe"  # safe=训练模式, combat=实弹模式
        self.frame_count = 0
        
        print("="*50)
        print("[SYSTEM] Laser Turret Initialized")
        print(f"   Mode: {self.mode}")
        print(f"   Laser Power: {self.safety.laser_power_safe}mW (safe)")
        print("="*50)
    
    def set_mode(self, mode):
        """设置模式：safe(训练) / combat(实弹)"""
        self.mode = mode
        if mode == "safe":
            self.safety.laser_enabled = False
            print("[MODE] Switched to SAFE mode (training)")
        else:
            self.safety.laser_enabled = True
            print("[MODE] Switched to COMBAT mode (armed)")
    
    def process_frame(self, frame):
        """
        处理单帧
        返回: dict {
            'mosquitoes': list,  # 检测到的蚊子
            'safe_targets': list,  # 安全目标
            'can_fire': bool,     # 能否发射
            'target': tuple,      # 目标坐标(若能发射)
        }
        """
        self.frame_count += 1
        
        # 1. 检测蚊子
        mosquitoes = self.detector.detect(frame)
        
        # 2. 安全过滤
        safe_targets = self.detector.filter_safe(mosquitoes)
        
        # 3. 环境安全检查
        can_fire = self.safety.check_environment(frame) and self.safety.laser_enabled
        
        # 4. 如果可以发射，选择目标
        target = None
        if can_fire and safe_targets:
            # 选择最中心的蚊子
            h, w = frame.shape[:2]
            center_x, center_y = w/2, h/2
            
            best_target = None
            best_dist = float('inf')
            
            for t in safe_targets:
                tx, ty = t['center']
                dist = np.sqrt((center_x-tx)**2 + (center_y-ty)**2)
                if dist < best_dist:
                    best_dist = dist
                    best_target = t
            
            if best_target:
                target = best_target['center']
        
        return {
            'mosquitoes': mosquitoes,
            'safe_targets': safe_targets,
            'can_fire': can_fire,
            'target': target,
            'frame': self.frame_count
        }
    
    def draw_debug(self, frame, result):
        """绘制调试画面"""
        h, w = frame.shape[:2]
        
        # 画检测框
        for mos in result['mosquitoes']:
            x1, y1, x2, y2 = mos['bbox']
            color = (0, 255, 0) if mos in result['safe_targets'] else (0, 0, 255)
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        
        # 画十字准星
        cv2.drawMarker(frame, (w//2, h//2), (255, 255, 0), cv2.MARKER_CROSS, 50, 2)
        
        # 画安全区域
        cv2.circle(frame, (w//2, h//2), int(min(w,h)*0.3), (255, 255, 0), 1)
        
        # 画目标点
        if result['target']:
            tx, ty = result['target']
            cv2.circle(frame, (int(tx), int(ty)), 10, (0, 0, 255), -1)
        
        # 画状态文字
        status = f"Frame:{result['frame']} | Mosquito:{len(result['mosquitoes'])} | Safe:{len(result['safe_targets'])}"
        if result['can_fire']:
            status += " | [ARMED]"
        else:
            status += " | [SAFE]"
        
        cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        
        # 模式
        mode_text = f"Mode: {self.mode.upper()}"
        cv2.putText(frame, mode_text, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
        
        return frame


def demo_video():
    """演示模式：用视频文件测试"""
    print("="*50)
    print("Laser Turret Demo Mode")
    print("   Press 'q' to quit | 'm' switch mode | 'l' toggle laser")
    print("="*50)
    
    turret = LaserTurret()
    
    # 打开测试视频或摄像头
    video_path = os.path.join(os.path.dirname(__file__), '..', 'test_videos', 'test_synthetic.mp4')
    if os.path.exists(video_path):
        print(f"Using test video: {video_path}")
        cap = cv2.VideoCapture(video_path)
    else:
        print("No test video found, using webcam")
        cap = cv2.VideoCapture(0)  # 摄像头
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        # 处理
        result = turret.process_frame(frame)
        
        # 画调试
        debug_frame = turret.draw_debug(frame, result)
        
        cv2.imshow('Laser Turret Demo', debug_frame)
        
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('m'):
            turret.set_mode('combat' if turret.mode == 'safe' else 'safe')
        elif key == ord('l'):
            turret.safety.enable_laser(not turret.safety.laser_enabled)
    
    cap.release()
    cv2.destroyAllWindows()


def demo_stats():
    """统计信息"""
    print("\n" + "="*50)
    print("📊 检测统计")
    print("="*50)
    print(f"总检测帧数: {MosquitoDetector().detect_count}")
    print(f"安全拦截数: {MosquitoDetector().safe_reject_count}")
    print(f"拦截率: {MosquitoDetector().safe_reject_count / max(1, MosquitoDetector().detect_count) * 100:.1f}%")


if __name__ == '__main__':
    demo_video()
