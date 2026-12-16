============================================================
IMDB 电影评论情感二分类系统 - Topic 1
《深度学习》课程设计
============================================================

一、项目简介
本项目基于 IMDB 电影评论数据集，利用 TensorFlow / Keras 搭建轻量级深度学习序列模型，实现影评情感二分类（好评 / 差评）。同时结合情感词典与规则增强，使系统能够处理英文、中文以及常见网络流行语。

二、运行环境与依赖
- Python 版本：3.12.14（Anaconda 环境 testntik）
- 主要依赖库：
  tensorflow 2.21.0
  numpy
  matplotlib
  streamlit

三、安装依赖库
  pip install tensorflow numpy matplotlib streamlit

四、项目文件清单
- train.py          模型训练脚本，生成模型与训练曲线
- predict.py        终端交互预测程序（支持中英文与流行语）
- app.py            Streamlit Web 交互界面程序
- lexicon.py        中英文情感词典与网络流行语库
- model.keras       训练完成的深度学习模型
- accuracy_curve.png  /  loss_curve.png  训练与验证过程曲线
- requirements.txt  部署所需依赖清单
- report_imdb_sentiment.docx  课程设计实验报告

五、运行步骤
1. 训练模型（首次运行会自动下载 IMDB 数据集）：
   python train.py
   运行后将生成 model.keras、accuracy_curve.png、loss_curve.png。

2. 终端交互预测：
   python predict.py
   根据提示输入英文或中文影评，程序会返回正面/负面类别与置信度。
   输入 exit 或 q 可退出程序。

3. 启动 Web 交互界面：
   streamlit run app.py
   浏览器访问 http://localhost:8501，在文本框中输入评论并点击 Predict 即可查看结果。

六、测试示例
- 英文输入："terrible film, not recomend mate!!" -> Negative
- 英文输入："this movie is great, double love love love" -> Positive
- 中文输入："这部电影太好看了，我非常喜欢" -> 好评
- 网络用语："yyds 这部电影绝绝子，天花板级别" -> 好评
- 单词测试："bad" / "badd" -> Negative

七、数据集信息
- 数据集名称：IMDB Movie Reviews Dataset（Keras 内置）
- 数据规模：共 50,000 条影评（25,000 训练集、25,000 测试集）
- 原始来源：Stanford AI Lab, Andrew Maas (2011)
- 链接：https://ai.stanford.edu/~amaas/data/sentiment/
- 说明：首次调用 tf.keras.datasets.imdb.load_data() 时自动下载，无需手动获取。

八、说明
本项目代码由课程设计过程中编写与整合，训练与推理环境均在 Anaconda (testntik) 下完成并测试通过。