# PRO-STARK：基于静态手势的抖音网页交互控制系统

通过普通 RGB 摄像头识别 7 种静态手势，映射为抖音网页版原生快捷键，实现非接触式视频浏览。

## 手势映射

所有手势均为**静态手型保持**，无需滑动或挥动。

| 手势 | 抖音快捷键 | 功能 | 按键后端 |
|---|---|---|---|
| ✋ 五指张开（PalmOpen） | `Space` | 播放 / 暂停 | pydirectinput |
| 👍 竖大拇指（ThumbsUp） | `Z` | 点赞 | pydirectinput |
| ✌️ 剪刀手（VSign） | `C` | 收藏 | pydirectinput |
| ☝️ 食指向上（IndexUp） | `↓` | 下一个视频 | pyautogui |
| 👇 食指向下（IndexDown） | `↑` | 上一个视频 | pyautogui |
| 👈 拇指向左（ThumbLeft） | `X` | 评论区开关 | pydirectinput |
| 👉 拇指向右（ThumbRight） | `G` | 关注 / 取消关注 | pydirectinput |

> **双后端设计**：字母键（Z/C/X/G/Space）走 pydirectinput，绕过 Chromium 的 `isTrusted` 合成事件过滤；方向键（↑/↓）走 pyautogui，正确处理扩展键扫描码。经验证，pyautogui 发送的字母键被抖音 React 事件监听器拒绝。

详细动作说明见 [gesture-guide.md](./gesture-guide.md)。

## 环境要求

- Windows 10 / 11
- Python 3.10
- 可用摄像头
- 浏览器打开 [douyin.com](https://douyin.com) 视频页面

## 安装

```bash
conda env create -f environment.yml
conda activate douyin_vision_env
```

## 使用

```bash
# 自检（可选）：验证依赖、MediaPipe、手势分类器
python verify.py

# 纯识别测试（可选）：只看摄像头识别，不触发动作
python gesture_test.py

# 正式运行：识别 + 触发抖音操作
python douyin_control.py
```

1. 打开抖音网页，停留在视频页面
2. 运行 `douyin_control.py`
3. 在摄像头前做手势
4. 按 `Q` 退出

终端输出示例：
```
[PRESS] key='z' backend=pydirectinput focused=True
```

## 文件清单

| 文件 | 说明 |
|---|---|
| `douyin_control.py` | 主程序：手势识别、动作映射、安全守卫、HUD 叠加 |
| `gesture_test.py` | 纯手势识别测试（含方向比率调试面板） |
| `verify.py` | 启动前自检脚本 |
| `gesture-guide.md` | 7 种手势的动作要点和故障排查 |
| `environment.yml` | conda 环境配置 |

## 关键配置

编辑 `douyin_control.py` 顶部常量：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `CAMERA_ID` | 0 | 摄像头索引 |
| `CAMERA_WIDTH / CAMERA_HEIGHT` | 1280×720 | 采集分辨率 |
| `MIN_DETECTION_CONFIDENCE` | 0.7 | MediaPipe 检测置信度 |
| `MIN_TRACKING_CONFIDENCE` | 0.7 | MediaPipe 跟踪置信度 |
| `ACTION_COOLDOWN` | 0.8 | 连续动作冷却间隔（秒） |
| `MIN_HAND_SPAN_RATIO` | 0.18 | 手部跨度占画面比例下限 |
| `DIRECTION_THRESHOLD` | 0.06 | 指向向量最小幅度 |
| `DIRECTION_RATIO` | 0.5 | 方向分量比率阈值（≈±60° 容差） |
| `THUMBS_UP_RATIO` | 0.95 | 点赞手势向上分量比率（≈±18° 容差） |
| `DOUYIN_WINDOW_KEYWORDS` | `["抖音", "Douyin", "douyin"]` | 抖音窗口匹配关键词 |

## 架构

系统采用"识别－动作"两层解耦：

- **GestureRecognizer**：MediaPipe Hands → 关节角度判定 → 7 种静态手势分类
- **ActionMapper**：手势 → 抖音快捷键（双后端 pydirectinput / pyautogui）
- **Guard**：窗口存在性、冷却、置信度三重安全闸
- **OneEuroFilter**：自适应 1€ 滤波器，平滑指尖轨迹
- **HUDRenderer**：OpenCV 叠加层显示手势、动作、焦点、冷却等信息

手势识别核心与具体应用完全独立，修改 `ActionMapper.execute()` 即可迁移到 PPT 翻页、菜谱控制、健身视频等场景。
