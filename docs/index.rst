VibKit Documentation
====================

VibKit 是一个工业振动信号智能诊断工具包，提供从数据加载、信号处理、特征工程、
诊断模型到可解释性与 Web 仪表板的端到端解决方案。

.. toctree::
   :maxdepth: 2
   :caption: 入门

   quickstart
   advanced

.. toctree::
   :maxdepth: 2
   :caption: API 参考

   api/index

.. toctree::
   :maxdepth: 1
   :caption: 项目

   ../README <https://github.com/yizhehao/vibkit#readme>
   ../CONTRIBUTING <https://github.com/yizhehao/vibkit/blob/main/CONTRIBUTING.md>
   ../CHANGELOG <https://github.com/yizhehao/vibkit/blob/main/CHANGELOG.md>

快速开始
--------

.. code-block:: python

   import vibkit
   print(vibkit.__version__)

   from vibkit.features import extract_all_features
   from vibkit.models import get_model

   # 提取 20 个时域+频域特征
   features = extract_all_features(signal, fs=12000)

   # 训练 SVM 分类器
   model = get_model("svm")
   model.train(X_train, y_train)
