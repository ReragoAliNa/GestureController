# Antigravity Advanced Gesture Controller (AI-Powered)

这是一个基于人工智能 (AI) 和计算机视觉的下一代手势控制系统。它不仅识别手部形状，还能理解**上下文语境 (Spatial Context)**，从而提供极高的准确率和防误触能力。

## 🧠 AI 核心技术 (New)

*   **KNN 机器学习分类器**: 取代了传统的硬编码规则，通过学习数据的特征来识别人手意图。
*   **上下文感知 (Context-Awareness)**:
    *   模型不仅看着你的手势 (如 "食指伸出")，还会看你的手在屏幕的**哪个位置**。
    *   **例子**: 系统学会了只有当手在屏幕**左侧控制区**伸出食指时，才是 "调节音量"；如果在屏幕右侧做同样动作，则会被智能忽略。这大大减少了误触。
*   **混合架构 (Hybrid Architecture)**: 结合了 ML 的灵活性和启发式算法的高响应速度。

## 📂 项目结构 (Project Structure)

```
GestureControllor/
├── src/
│   ├── core/           # 核心视觉处理 (HandTracking)
│   ├── ml/             # 机器学习模型与分类器 (Classifier)
│   ├── utils/          # 工具库 (Volume Control, Data Gen)
│   └── main.py         # 程序入口
├── models/             # 数据集与模型文件 (.csv, .pkl)
├── configs/            # 配置文件
├── requirements.txt    # 依赖列表
└── README.md           # 说明文档
```

## ✨ 核心功能 & 手势

| 功能 | 手势 | AI 判定逻辑 |
| :--- | :--- | :--- |
| **滑块控音** | 🟢 **食指伸出** | 需同时满足：手型匹配 + **位于屏幕左侧区域** |
| **播放/暂停** | ✌️ **剪刀手/V** | 全屏识别 (带 1秒 冷却) |
| **静音** | 🔇 **握拳** (Fist) | 需保持 0.5秒 以防误触 |
| **最大音量** | ✋ **张开手掌** | 需保持 0.5秒 以防误触 |
| **锁定/解锁** | 🤘 **摇滚手势** | 最高优先级，全局生效 |

## 🚀 安装与运行

1.  **环境配置**:
    ```powershell
    python -m venv venv
    .\venv\Scripts\activate
    pip install -r requirements.txt
    ```

2.  **启动程序**:
    ```powershell
    python src/main.py
    ```

3.  **验证模型准确率**:
    我们提供了一个脚本来验证 AI 模型的性能 (当前准确率 >99%)：
    ```powershell
    python src/ml/verify_model.py
    ```

## 🎓 模型训练指南 (自定义手势)

如果你觉得默认手势不顺手，可以自己训练！

1.  运行程序，按键盘 **`t`** 键进入 **训练模式 (Training Mode)**。
2.  做出你想要的手势。
3.  按对应数字键记录数据 (建议每个手势录制 50-100 帧):
    *   `1`: 滑块 (Slider)
    *   `2`: 播放/暂停 (Media)
    *   `3`: 锁定 (Lock)
    *   `4`: 静音 (Mute)
    *   `5`: 最大声 (Max)
4.  按 **`s`** 键保存并训练新模型。系统会即刻应用你的个人模型。

## 🔧 技术栈
*   **Core**: Python, OpenCV, MediaPipe
*   **AI/ML**: Scikit-Learn (KNN), NumPy, Pandas
*   **System**: Pycaw (Windows Audio API)

## 📄 许可证
MIT License
