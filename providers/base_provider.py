"""Provider抽象基类"""
from abc import ABC, abstractmethod
from typing import Tuple, Callable, Dict, Any, Optional

from framework.base_operator import BaseOperator


class BaseProvider(ABC):
    """算子实现来源的抽象基类

    负责根据算子名，返回可调用的实现函数。
    """

    @property
    @abstractmethod
    def name(self) -> str:
        """Provider名称: flagos / vllm"""
        ...

    @abstractmethod
    def setup(self):
        """初始化环境（延迟import）"""
        ...

    @abstractmethod
    def get_impl(
        self,
        op_name: str,
        operator: BaseOperator
    ) -> Tuple[Optional[Callable], Dict[str, str]]:
        """获取算子实现

        Args:
            op_name: 算子名
            operator: 算子对象（用于获取library等信息）

        Returns:
            (impl_fn, impl_info)
            impl_fn: 可调用函数，签名 fn(**inputs) -> output
            impl_info: 实现信息字典 {"source": "...", "type": "triton/cuda/pytorch"}
            如果该Provider没有该算子实现，返回 (None, {})
        """
        ...

    def teardown(self):
        """清理环境（可选）"""
        pass
