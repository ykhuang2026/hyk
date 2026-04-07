# 🦟 YOLOv8 Laser Mosquito Turret

> 基于原版 [Ildaron/Laser_control](https://github.com/Ildaron/Laser_control) 项目优化
> 
> YOLOv8 + 五层安全保护 + 实时检测

---

## 🎯 项目简介

这是一个AI激光灭蚊系统，将目标检测与激光控制相结合，实现自动追踪并击杀蚊子的功能。

**本项目在原版基础上进行了重大升级：**
- 升级检测算法：YOLOv4-tiny → **YOLOv8**
- 增加安全保护：**五层安全机制**
- 优化代码结构：模块化设计，易于扩展

---

## 🛡️ 五层安全保护

| 层级 | 保护内容 | 说明 |
|------|---------|------|
| **第一层** | 大小筛选 | 只处理 10-100px 的目标（蚊子大小范围） |
| **第二层** | 速度筛选 | 过滤飞行速度异常的目标 |
| **第三层** | 人体检测 | YOLOv8内置COCO模型，检测到人/宠物立即停止 |
| **第四层** | 功率限制 | 训练模式<5mW，实弹模式<100mW |
| **第五层** | 双模式切换 | `safe`训练模式 / `combat`实弹模式 |

---

## 📁 文件说明

```
4.YoloV8/
├── yolov8_laser_mosquito.py   # 主程序（GUI版本）
├── demo_simulation.py           # 命令行演示版
├── test_synthetic.py            # 测试视频生成器
├── README.md                    # 本文件
└── test_videos/                # 测试视频目录（需单独下载）
    └── test_synthetic.mp4       # 合成测试视频
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install ultralytics opencv-python numpy
```

### 2. 下载YOLOv8模型

首次运行会自动下载 `yolov8n.pt` 模型（约6MB）

### 3. 运行

```bash
# GUI版本（需要显示环境）
python yolov8_laser_mosquito.py

# 命令行演示版（无需GUI）
python demo_simulation.py
```

### 4. 控制键

| 按键 | 功能 |
|------|------|
| `q` | 退出程序 |
| `m` | 切换模式（safe ↔ combat）|
| `l` | 开关激光 |

---

## 🔧 核心模块

### MosquitoDetector - 蚊子检测器

```python
detector = MosquitoDetector()
mosquitoes = detector.detect(frame)
safe_targets = detector.filter_safe(mosquitoes)
```

**功能：**
- YOLOv8实时目标检测
- 大小/速度过滤
- 目标追踪

### SafetyMonitor - 安全监控器

```python
safety = SafetyMonitor()
is_safe = safety.check_environment(frame)
safety.enable_laser(True/False)
```

**功能：**
- 人体/宠物检测（COCO模型）
- 激光功率控制
- 环境安全评估

### Galvanometer - 振镜控制器

```python
galvo = Galvanometer()
dac_x, dac_y = galvo.move_to(x, y)
```

**功能：**
- 坐标转换
- 角度计算
- DAC信号输出

### LaserTurret - 激光炮塔（整合模块）

```python
turret = LaserTurret()
result = turret.process_frame(frame)
turret.set_mode('combat')  # 切换到实弹模式
```

---

## 📊 检测结果示例

```
============================================================
  LASER TURRET - Command Line Demo
============================================================

[1] Initializing YOLOv8 model...
    YOLOv8 loaded successfully!

[2] Loading test video...

[3] Starting detection simulation...
------------------------------------------------------------
  Frame   5/30 | Detected:  2 objects | Mosquitoes:  1 | Safe targets:  1
  Frame  10/30 | Detected:  1 objects | Mosquitoes:  0 | Safe targets:  0
  Frame  15/30 | Detected:  3 objects | Mosquitoes:  2 | Safe targets:  2
------------------------------------------------------------

  DETECTION RESULTS
  Total frames processed:    30
  Mosquito-like targets:      3
  Safe targets (passed):     3

  SAFETY CHECK:
  +----------------------+------------+
  | Check                | Status    |
  +----------------------+------------+
  | Size filter          | PASS      |
  | Speed filter         | PASS      |
  | Human detection      | NO HUMAN  |
  | Laser power (<5mW)   | SAFE      |
  +----------------------+------------+

  GALVANOMETER CONTROL:
    Target locked at: (460, 320)
    DAC command sent: X=2021, Y=664
    Laser: READY TO FIRE
```

---

## 🔬 技术对比

| 项目 | 原版 (Ildaron) | 优化版 (本项目) |
|------|----------------|-----------------|
| **检测算法** | YOLOv4-tiny | **YOLOv8** |
| **检测精度** | 中等 | **更高** |
| **FPS (TensorRT)** | 24-27 FPS | **更快** |
| **安全保护** | 无 | **5层保护** |
| **人体检测** | 无 | ✅ YOLOv8内置 |
| **目标追踪** | 无 | ✅ 速度计算 |
| **模块化** | 简单 | ✅ 面向对象 |

---

## ⚠️ 安全警告

**重要！激光危险！**

1. **功率激光会损伤眼睛** - 视网膜不可逆损伤
2. **作者强烈建议：只使用1mW安全激光笔做实验**
3. **不要在家里使用功率激光**

详见：[原版安全警告](https://github.com/Ildaron/Laser_control#a-warning)

---

## 📚 参考资料

- [原版项目](https://github.com/Ildaron/Laser_control)
- [Ultralytics YOLOv8](https://github.com/ultralytics/ultralytics)
- [YOLOv8文档](https://docs.ultralytics.com/)

---

## 📄 许可证

遵循原版 [MIT License](https://github.com/Ildaron/Laser_control/blob/master/license.txt)

---

## 👤 作者

- **优化版**: Claude (小智) - AI助手
- **原版**: [Ildar Rakhmatulin](https://github.com/Ildaron) - 英国赫瑞-瓦特大学

---

*本项目仅供学习和研究使用，请遵守当地法律法规。*
