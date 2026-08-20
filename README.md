# Flagtests - 单算子性能测试框架

在同一台NV GPU上，对比FlagOS算子库（FlagGems/FlagGems-vllm/FlagAttention）vs vLLM实现的单算子性能。

## 架构设计

- **两个Docker分别运行**：FlagOS和vLLM环境依赖冲突，分别在各自Docker中运行测试
- **共享测试框架**：framework/、operators/、cases/ 代码在两个环境中共用
- **结果JSON对比**：各自生成JSON，用compare.py做对比分析

## 目录结构

```
Flagtests/
├── run.py                     # CLI入口（两个Docker共用）
├── compare.py                 # 结果对比工具
├── framework/                 # 核心框架（环境无关）
│   ├── base_operator.py      # 算子基类
│   ├── registry.py           # 算子注册表
│   ├── timer.py              # GPU计时
│   ├── runner.py             # 测试执行
│   └── reporter.py           # JSON输出
├── providers/                 # 环境相关层（唯一涉及import的地方）
│   ├── flagos_provider.py    # FlagOS算子加载
│   └── vllm_provider.py      # vLLM算子加载
├── operators/                 # 算子定义（按算子分目录）
│   ├── swiglu/
│   │   └── operator.py       # 输入准备 + 理论计算
│   └── ...
├── cases/                     # Workload定义（YAML）
│   ├── _template.yaml        # 模板，供训推同事参考
│   └── demo/
│       └── swiglu.yaml       # 示例用例
└── results/                   # 输出JSON
```

## 快速开始

### 1. FlagOS Docker环境测试

```bash
cd /data/jianheng/works/Flagos/Flagtests

# 运行单个case
python run.py --provider flagos --case cases/demo/swiglu.yaml

# 运行目录下所有case
python run.py --provider flagos --case-dir cases/demo/
```

输出: `results/swiglu_flagos.json`（按算子名命名）

### 2. vLLM Docker环境测试

切换到vLLM Docker环境，运行相同命令：

```bash
python run.py --provider vllm --case cases/demo/swiglu.yaml
```

输出: `results/swiglu_vllm.json`

### 3. 对比结果

**两次测试完成后**，单独执行compare：

```bash
# 方式1：指定算子名，自动查找文件
python compare.py --operator swiglu
# 自动读取 swiglu_flagos.json 和 swiglu_vllm.json
# 输出到 swiglu_comparison.json

# 方式2：手动指定文件
python compare.py \
  --flagos results/swiglu_flagos.json \
  --vllm results/swiglu_vllm.json
```

输出示例：
```
🟢 swiglu              llama3_ffn_small_batch
    FlagOS:   0.1234 ms  (  123.45 GFLOPS)
    vLLM:     0.2345 ms  (   65.43 GFLOPS)
    Speedup: 1.90x (FlagOS faster)
```

## Case文件格式

参考 `cases/_template.yaml`：

```yaml
definition_name: swiglu
operator: swiglu
library: flaggems

workloads:
  - name: "llama3_ffn_small_batch"
    source: "Llama-3.1-8B, FFN层, batch=1, seq=128"
    var_axes:
      M: 128
      N: 7168
    dtype: bfloat16
```

**给训推同事的说明**：
- `const_axes`: 模型架构决定的固定参数（如hidden_size, num_heads）
- `var_axes`: 运行时变化的参数（如batch, seq_len）
- `source`: 请详细说明来源（模型名、版本、阶段、场景）

## 添加新算子

1. 在 `operators/` 下创建目录，如 `operators/new_op/`
2. 实现 `operator.py`:

```python
from framework.registry import register_operator
from framework.base_operator import BaseOperator

@register_operator("new_op")
class NewOpOperator(BaseOperator):
    @property
    def name(self) -> str:
        return "new_op"
    
    @property
    def library(self) -> str:
        return "flaggems_vllm"  # 或 flaggems / flagattention
    
    def prepare_inputs(self, **params):
        # 根据params生成输入tensor
        ...
    
    def compute_flops(self, **params):
        # 理论FLOPs计算
        ...
    
    def compute_bytes(self, **params):
        # 理论访存量计算
        ...
```

3. 创建 `__init__.py` 导入算子
4. 在 `cases/` 下添加对应的workload YAML

## 依赖

- FlagOS Docker: flaggems, flaggems_vllm, flagattention
- vLLM Docker: vllm, flash-attn (可选)
- 通用: torch, pyyaml

## Phase 1 目标

框架验证，实现5个代表性算子：
- [x] swiglu (flaggems) - 激活函数
- [ ] flash_mla (flaggems_vllm) - Attention
- [ ] fused_moe (flaggems_vllm) - MoE
- [ ] rms_norm (flaggems) - Normalization
- [ ] mhc_post (flaggems_vllm) - MLA融合算子

## 参考

- 设计方案: `.claude/plan.md`
- FlagOpBench: `/data/jianheng/works/FlagOpBench`
- 算子列表: `../keyoplist.md`
