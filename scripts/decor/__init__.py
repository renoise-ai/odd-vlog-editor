"""物体配包装库（手法库 D 类）：识别到什么物体就配什么包装，每个包装是一条和开场同样接口的轨道（见 openers/base.py 的 Track）。

一个主题一个文件，文件里定义 REGISTRY（编号 → 轨道类）和 NAMES（编号 → 中文名），这里自动收集；
模板镜头位 effects 里的 D 条目和计划里的 tracks 会按编号挂上（openers.collect）。"""
import importlib, pkgutil

REGISTRY, NAMES = {}, {}
for _m in pkgutil.iter_modules(__path__):
    _mod = importlib.import_module(f'{__name__}.{_m.name}')
    REGISTRY.update(getattr(_mod, 'REGISTRY', {}))
    NAMES.update(getattr(_mod, 'NAMES', {}))

import openers
openers.REGISTRY.update(REGISTRY)
openers.NAMES.update(NAMES)
