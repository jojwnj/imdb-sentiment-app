## 在线体验 (Live Demo)
https://imdb-sentiment-sndxx.streamlit.app

## 项目简介
本项目基于 Keras 内置的 IMDB 电影评论数据集，使用 TensorFlow / Keras 构建轻量级深度学习模型，实现影评情感二分类（好评 / 差评）。同时结合中英文情感词典与规则增强，支持英语、中文以及常见网络流行语输入，并输出置信度。

## 技术方案
- 模型: `Sequential`
- 结构: `Embedding(10000, 64)` → `GlobalAveragePooling1D` → `Dense(32, ReLU)` → `Dropout(0.3)` → `Dense(1, Sigmoid)`
- 参数量: 642,113 (约 2.45 MB)
- 训练配置: `num_words=10000`, `MAXLEN=200`, `batch_size=128`, `epochs=10`, `validation_split=0.2`
- 测试集结果: **Test Accuracy 85.79%**, Test Loss 0.3941

## 文件说明
| 文件 | 说明 |
|---|---|
| `train.py` | 训练模型，生成 `model.keras` 与曲线图 |
| `predict.py` | 终端交互预测（支持 exit / continue） |
| `app.py` | Streamlit Web 交互界面 |
| `lexicon.py` | 中英文情感词典 + Gen Z / 小红书流行语 |
| `model.keras` | 训练好的模型 |
| `requirements.txt` | 云端部署依赖 |

## 本地运行

```bash
pip install tensorflow numpy matplotlib streamlit
python train.py
python predict.py
streamlit run app.py
```

## 测试示例

| 输入 | 预测 |
|---|---|
| `bad` / `badd` | Negative |
| `this movie is lit, total banger fr fr` | Positive |
| `垃圾` | 差评 |
| `yyds 这部电影绝绝子` | 好评 |
| `这部电影真的让我非常失望。原本以为会有精彩的情节和用心的表演，结果整部片子节奏拖沓、剧情老套，很多桥段都让人感到无聊。演员的表演也显得生硬，情绪不够真实，台词像在背稿子，完全无法带动观众入戏。特效和画面虽然勉强能看，但掩盖不了故事本身的空洞。最让人无语的是结局，前面铺垫了那么久，最后却草草收尾，感觉浪费时间。看到一半就想快进，甚至差点睡着。本来期待很高，结果却是今年看过最差的一部，完全不推荐大家去看，浪费钱又浪费心情，实在太烂了。` | 差评 |
| ` This movie is crazy good, it hits different from the very start. Some scenes are wild, chaotic, messy, unhinged and totally over-the-top, but that raw, messy energy is what makes it so brilliant. The plot is insane in the best possible way, full of shocking twists that hold my attention nonstop. The acting is loud and unruly, yet every performer feels so alive. A few shots look rough, janky and imperfect, but that gritty, unpolished look only makes the film more memorable. It feels reckless and bold, not safe or boring at all. I love how it mixes silly jokes with touching, emotional moments. The soundtrack is loud and aggressive, and it fits the vibe perfectly. Even its flaws feel intentional and charming. I never felt tired or bored while watching. This is such a fantastic ride, I really recommend it. I will rewatch it soon and give it four and a half stars.` | positive |
