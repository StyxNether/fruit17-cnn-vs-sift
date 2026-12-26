"""角色 D 的评测收口代码（2c 备料已完成，3 收口等 B 的 14 个 CNN 指标）。

- ``schema``：22 个正式指标清单与三张表的字段；
- ``validate``：指标/config/日志校验；
- ``summarize``：公开零参 ``summarize()`` 与三张表 CSV/MD 生成；
- ``charts``：只读三张表生成图；
- ``reproduce``：按指标 env 在临时目录复现抽检；
- ``package``：提交包生成（必须 22/22 且收口交付物齐全）。
"""
