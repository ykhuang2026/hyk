"""
测试视频生成器 - 生成模拟蚊子飞行的测试视频
用于在没有真实蚊子视频时测试代码
"""

import cv2
import numpy as np
import os


class SyntheticMosquitoVideo:
    """生成模拟蚊子飞行的合成视频"""
    
    def __init__(self, width=640, height=480, num_objects=3):
        self.width = width
        self.height = height
        self.num_objects = num_objects
        
        # 模拟蚊子：随机位置+随机速度
        self.mosquitoes = []
        for i in range(num_objects):
            self.mosquitoes.append({
                'x': np.random.randint(50, width-50),
                'y': np.random.randint(50, height-50),
                'vx': np.random.uniform(-3, 3),  # 速度
                'vy': np.random.uniform(-2, 2),
                'size': np.random.randint(8, 15),  # 大小
                'color': (180, 100, 50)  # 棕色（蚊子颜色）
            })
        
        # 偶尔出现的"大物体"（用于测试过滤）
        self.noise_objects = []
    
    def update(self):
        """更新蚊子位置"""
        for m in self.mosquitoes:
            # 移动
            m['x'] += m['vx']
            m['y'] += m['vy']
            
            # 边界反弹
            if m['x'] < 20 or m['x'] > self.width - 20:
                m['vx'] = -m['vx']
            if m['y'] < 20 or m['y'] > self.height - 20:
                m['vy'] = -m['vy']
            
            # 随机改变方向（模拟飞行轨迹）
            if np.random.random() < 0.05:
                m['vx'] += np.random.uniform(-0.5, 0.5)
                m['vy'] += np.random.uniform(-0.5, 0.5)
                # 限制速度
                m['vx'] = np.clip(m['vx'], -3, 3)
                m['vy'] = np.clip(m['vy'], -2, 2)
    
    def draw(self, frame):
        """绘制蚊子"""
        for m in self.mosquitoes:
            # 画蚊子（椭圆+翅膀）
            x, y = int(m['x']), int(m['y'])
            s = m['size']
            
            # 身体
            cv2.ellipse(frame, (x, y), (s//3, s), 0, 0, 360, m['color'], -1)
            
            # 翅膀（两个小白点）
            cv2.circle(frame, (x-s, y-s//2), 2, (200, 200, 200), -1)
            cv2.circle(frame, (x+s, y-s//2), 2, (200, 200, 200), -1)
        
        return frame
    
    def create_frame(self):
        """创建单帧"""
        # 深色背景（模拟夜晚）
        frame = np.ones((self.height, self.width, 3), dtype=np.uint8) * 30
        
        # 添加一些纹理（模拟环境）
        noise = np.random.randint(0, 20, (self.height, self.width, 3), dtype=np.uint8)
        frame = cv2.add(frame, noise)
        
        # 画蚊子
        frame = self.draw(frame)
        
        # 画十字准星
        cv2.drawMarker(frame, (self.width//2, self.height//2), (0, 255, 255), cv2.MARKER_CROSS, 30, 2)
        
        # 画边框
        cv2.rectangle(frame, (5, 5), (self.width-5, self.height-5), (50, 50, 50), 2)
        
        return frame


def generate_test_video(output_path='test_synthetic.mp4', duration=10, fps=30):
    """生成测试视频"""
    print(f"生成测试视频: {output_path}")
    print(f"分辨率: 640x480, 时长: {duration}秒, FPS: {fps}")
    
    generator = SyntheticMosquitoVideo(width=640, height=480, num_objects=5)
    
    # 创建VideoWriter
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    writer = cv2.VideoWriter(output_path, fourcc, fps, (640, 480))
    
    total_frames = duration * fps
    
    for i in range(total_frames):
        generator.update()
        frame = generator.create_frame()
        writer.write(frame)
        
        if (i + 1) % 30 == 0:
            print(f"进度: {i+1}/{total_frames} 帧")
    
    writer.release()
    print(f"✅ 视频生成完成: {output_path}")
    
    # 返回文件大小
    size = os.path.getsize(output_path)
    print(f"文件大小: {size / 1024 / 1024:.2f} MB")


def test_with_webcam():
    """使用网络摄像头实时测试（如果有）"""
    print("尝试打开摄像头...")
    cap = cv2.VideoCapture(0)
    
    if not cap.isOpened():
        print("❌ 没有找到摄像头")
        print("将使用合成视频进行测试")
        return False
    
    print("✅ 摄像头已打开")
    cap.release()
    return True


def create_download_script():
    """创建下载真实视频的脚本（需要手动下载）"""
    script = '''
# 真实测试视频下载链接
# 请访问以下网站手动下载测试视频:

1. Pixabay (免费)
   https://pixabay.com/videos/search/mosquito/
   
2. Pexels (免费)
   https://www.pexels.com/search/videos/mosquito/
   
3. Videvo (免费)
   https://www.videvo.net/stock-video-footage/mosquito/

下载后将视频放到 test_videos/ 目录
'''
    
    with open('download_real_videos.txt', 'w', encoding='utf-8') as f:
        f.write(script)
    
    print("已创建下载说明: download_real_videos.txt")


if __name__ == '__main__':
    import sys
    
    # 创建测试目录
    test_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(os.path.join(test_dir, '..', 'test_videos'), exist_ok=True)
    
    # 生成合成测试视频
    output = os.path.join(test_dir, '..', 'test_videos', 'test_synthetic.mp4')
    generate_test_video(output, duration=10, fps=30)
    
    print("\n" + "="*50)
    print("Test video generated!")
    print("="*50)
    print(f"\nNext run:")
    print(f"  D:\\ComfyUI-aki-v2\\python\\python.exe yolov8_laser_mosquito.py")
