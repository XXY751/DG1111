# test.py
import argparse
import os
import random
from pathlib import Path
from types import SimpleNamespace
from collections import OrderedDict
from typing import List, Dict, Any

import yaml
import numpy as np
import torch
import importlib

# ---------------- 必要项目内模块 ----------------
try:
    from datasets.dataset import LoadDataset
    from evaluator import Evaluator
except ImportError as e:
    print(f"[错误] 导入必需模块失败 (LoadDataset, Evaluator): {e}")
    print("请确保 datasets/dataset.py 和 evaluator.py 位于正确的路径下。")
    exit(1)


# ================== 辅助函数 ==================
def setup_seed(seed: int = 0):
    """设置随机器种子以确保可复现性"""
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True


def load_config(config_path: str) -> dict:
    """加载 YAML 配置文件"""
    cfg_file = Path(config_path)
    if not cfg_file.is_file():
        raise FileNotFoundError(f"配置文件未找到: {config_path}")
    with open(cfg_file, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise TypeError(f"配置文件 {config_path} 未能加载为字典。")
    return config


def import_model_from_config(model_cfg: dict):
    """
    根据配置加载模型类，而非在代码里硬编码分支。
    需要以下键：
        - import_path: 字符串，如 "improved.models.model"
        - class_name:  字符串，如 "Model"
    """
    required = ["import_path", "class_name"]
    for k in required:
        if k not in model_cfg:
            raise KeyError(f"[配置缺失] model.{k} 未提供。")

    try:
        module = importlib.import_module(model_cfg["import_path"])
    except Exception as e:
        raise ImportError(f"[错误] 无法 import 模块 '{model_cfg['import_path']}': {e}")

    try:
        ModelClass = getattr(module, model_cfg["class_name"])
    except AttributeError:
        raise AttributeError(
            f"[错误] 模块 '{model_cfg['import_path']}' 中未找到类 '{model_cfg['class_name']}'。"
        )
    return ModelClass


def normalize_state_dict(sd: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """去掉 DataParallel 的 'module.' 前缀"""
    new_state = OrderedDict()
    for k, v in sd.items():
        name = k[7:] if isinstance(k, str) and k.startswith("module.") else k
        new_state[name] = v
    return new_state


def load_state_dict_from_ckpt(ckpt_path: Path) -> Dict[str, torch.Tensor]:
    """
    从 ckpt 路径加载 state_dict。
    兼容几种常见保存格式：
        1) 直接是 state_dict（key->tensor）
        2) 包含 'state_dict' 键的字典
        3) 常见外层键：'model'/'net'/'ema'/'weights'
    """
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"[错误] 模型权重文件不存在: {ckpt_path}")

    obj = torch.load(ckpt_path, map_location="cpu")

    # 情况A：直接是 state_dict
    if isinstance(obj, dict) and obj and all(isinstance(v, torch.Tensor) for v in obj.values()):
        return normalize_state_dict(obj)

    # 情况B：外面包了一层
    if isinstance(obj, dict):
        if "state_dict" in obj and isinstance(obj["state_dict"], dict):
            return normalize_state_dict(obj["state_dict"])
        for key in ["model", "net", "ema", "weights"]:
            if key in obj and isinstance(obj[key], dict):
                return normalize_state_dict(obj[key])

    raise ValueError(
        f"[错误] 未识别的权重格式: {ckpt_path}\n"
        f"支持：(1) 直接state_dict；(2) 包含 'state_dict' 键；或常见键如 'model'/'net'/'ema'/'weights'。"
    )


def resolve_ckpt_paths(model_cfg: dict) -> List[Path]:
    """
    按配置解析 N 折权重路径：
      - 优先使用 model.ckpts (list)
      - 否则使用 model.ckpt_glob (glob pattern)
      - 二者皆无则报错
    """
    paths: List[Path] = []
    if "ckpts" in model_cfg:
        if not isinstance(model_cfg["ckpts"], list) or not model_cfg["ckpts"]:
            raise ValueError("[配置错误] model.ckpts 必须是非空列表。")
        paths = [Path(p) for p in model_cfg["ckpts"]]
    elif "ckpt_glob" in model_cfg:
        pattern = model_cfg["ckpt_glob"]
        paths = sorted(Path(".").glob(pattern)) if not Path(pattern).is_absolute() else sorted(Path("/").glob(pattern.lstrip("/")))
        if not paths:
            raise FileNotFoundError(f"[配置错误] ckpt_glob 未匹配到任何文件: {pattern}")
    else:
        raise KeyError("[配置缺失] 需要提供 model.ckpts 或 model.ckpt_glob 之一。")

    # 基础存在性检查
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"[配置错误] 权重文件不存在: {p}")
    return paths


# ================== 集成封装 ==================
class EnsembleWrapper(torch.nn.Module):
    """
    将多个子模型封装为一个“模型”，顺序执行并平均输出。
    - 显存友好
    - 集成方式：平均 logits（默认）或平均 softmax 概率
    - 兼容 Evaluator 调用：提供 forward 与 inference 两种接口
    """
    def __init__(
        self,
        ModelClass,
        params: SimpleNamespace,
        ckpt_paths: List[Path],
        ensemble_method: str = "logits",
        strict_load: bool = True,
        device: torch.device = torch.device("cpu")
    ):
        super().__init__()
        assert ensemble_method in ("logits", "probs"), "ensemble_method 只能是 'logits' 或 'probs'。"
        self.ensemble_method = ensemble_method
        self.device = device
        self.models = torch.nn.ModuleList()
        self._sub_has_inference: bool = False  # 子模型是否自带 inference

        # 创建并加载每个子模型
        for idx, ckpt in enumerate(ckpt_paths):
            sub_model = ModelClass(params)
            state = load_state_dict_from_ckpt(ckpt)
            # strict_load 控制严格匹配
            res = sub_model.load_state_dict(state, strict=strict_load)
            if not strict_load and isinstance(res, tuple):
                missing, unexpected = res
                if missing:
                    print(f"[警告] 子模型#{idx} 缺失权重: {missing}")
                if unexpected:
                    print(f"[警告] 子模型#{idx} 多余权重: {unexpected}")
            sub_model.to(self.device)
            sub_model.eval()
            self.models.append(sub_model)

        # 只要第一个子模型有 inference，就认为大家都有（约定）
        if len(self.models) > 0 and hasattr(self.models[0], "inference") and callable(getattr(self.models[0], "inference")):
            self._sub_has_inference = True

        print(f"[信息] 集成模型已就绪，子模型数量: {len(self.models)}，集成方式: {self.ensemble_method}，"
              f"子模型提供 inference: {self._sub_has_inference}")

    @torch.no_grad()
    def _aggregate(self, outputs: List[torch.Tensor]) -> torch.Tensor:
        """对各子模型输出做平均（logits 或 probs）"""
        agg = None
        for out in outputs:
            if self.ensemble_method == "probs":
                out = torch.softmax(out, dim=1)  # 假设类别维为 dim=1
            if agg is None:
                agg = out
            else:
                agg = agg + out
        return agg / len(outputs)

    @torch.no_grad()
    def forward(self, *args, **kwargs):
        """
        兼容直接作为 nn.Module 使用（某些 Evaluator 会直接调用 model(x)）。
        这里默认各子模型 forward 返回 logits。
        """
        outs = []
        for m in self.models:
            outs.append(m(*args, **kwargs))
        return self._aggregate(outs)

    @torch.no_grad()
    def inference(self, *args, **kwargs):
        """
        兼容 Evaluator 以 model.inference(...) 方式调用的场景。
        若子模型提供 inference，则逐个调用；否则退回 forward。
        """
        outs = []
        if self._sub_has_inference:
            for m in self.models:
                outs.append(m.inference(*args, **kwargs))
        else:
            # 没有 inference 时，走 forward；为避免重复 softmax 两次，这里直接复用 forward 的逻辑
            for m in self.models:
                outs.append(m(*args, **kwargs))
        return self._aggregate(outs)


# ================== 主流程 ==================
def main():
    parser = argparse.ArgumentParser(description="SleepDG 多折集成评估（完全由配置文件驱动）")
    parser.add_argument("--config", type=str, required=True, help="用于测试的 YAML 配置文件路径")
    args = parser.parse_args()

    # -------- 加载配置 --------
    try:
        cfg = load_config(args.config)
        print("[信息] 已加载测试配置：")
        print(yaml.dump(cfg, indent=2, allow_unicode=True))
    except (FileNotFoundError, TypeError, yaml.YAMLError) as e:
        print(f"[错误] 加载或解析配置文件失败: {e}")
        return

    # 统一以命名空间访问
    params = SimpleNamespace(**cfg)

    # -------- 必要键检查 --------
    required_top = ["datasets_dir", "test_dataset", "batch_size", "num_workers"]
    for k in required_top:
        if not hasattr(params, k):
            print(f"[错误] 配置缺少必要键: {k}")
            return
    if not hasattr(params, "model") or not isinstance(params.model, dict):
        print("[错误] 配置缺少必要键: model（应为字典，包含 import_path/class_name/ckpts 或 ckpt_glob 等）")
        return

    model_cfg = params.model
    if "ensemble_method" not in model_cfg:
        model_cfg["ensemble_method"] = "logits"
    if "strict_load" not in model_cfg:
        model_cfg["strict_load"] = True
    if "use_dataparallel" not in model_cfg:
        model_cfg["use_dataparallel"] = False

    # -------- 环境与随机种子 --------
    if hasattr(params, "gpus"):
        os.environ["CUDA_VISIBLE_DEVICES"] = str(params.gpus)
    if hasattr(params, "seed"):
        setup_seed(int(params.seed))

    # -------- GPU 诊断 --------
    print("\n--- GPU 诊断 ---")
    print(f"CUDA_VISIBLE_DEVICES: {os.getenv('CUDA_VISIBLE_DEVICES')}")
    print(f"torch.cuda.is_available(): {torch.cuda.is_available()}")
    print(f"torch.cuda.device_count(): {torch.cuda.device_count()}")
    if torch.cuda.is_available():
        current_device_index = torch.cuda.current_device()
        print(f"当前设备索引: {current_device_index}")
        print(f"设备名称: {torch.cuda.get_device_name(current_device_index)}")
    print("---------------------\n")

    # -------- 解析权重列表 --------
    try:
        ckpt_paths = resolve_ckpt_paths(model_cfg)
        print("[信息] 将加载以下权重进行集成：")
        for p in ckpt_paths:
            print(f"  - {p}")
    except Exception as e:
        print(f"[错误] 权重解析失败: {e}")
        return

    # -------- 动态导入模型类 --------
    try:
        ModelClass = import_model_from_config(model_cfg)
    except Exception as e:
        print(f"[错误] 加载模型类失败: {e}")
        return

    # -------- 加载测试数据集（只加载 test）--------
    print(f"[信息] 加载测试数据集: {params.test_dataset} ...")
    try:
        load_params = SimpleNamespace(
            datasets_dir=params.datasets_dir,
            test_dataset=params.test_dataset,  # 复用为“指定测试集”
            batch_size=params.batch_size,
            num_workers=params.num_workers
        )
        data_loader_dict, _ = LoadDataset(load_params).get_data_loader()
        if "test" in data_loader_dict and len(data_loader_dict["test"]) > 0:
            test_loader = data_loader_dict["test"]
        else:
            # 兜底策略
            if "val" in data_loader_dict and len(data_loader_dict["val"]) > 0:
                print("[警告] 'test' 为空，使用 'val' 加载器作为测试加载器。")
                test_loader = data_loader_dict["val"]
            elif "train" in data_loader_dict and len(data_loader_dict["train"]) > 0:
                print("[警告] 'test' 和 'val' 均为空，使用 'train' 加载器作为测试加载器。")
                test_loader = data_loader_dict["train"]
            else:
                raise ValueError(f"无法为测试数据集加载数据: {params.test_dataset}。所有加载器均为空。")
        print(f"[信息] 测试数据加载完成。批次数: {len(test_loader)}")
    except Exception as e:
        print(f"[错误] 加载数据集 '{params.test_dataset}' 失败: {e}")
        return

    # -------- 构建集成模型 --------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("[信息] 构建集成模型 ...")
    try:
        ensemble = EnsembleWrapper(
            ModelClass=ModelClass,
            params=params,  # 将完整 params 传入，便于模型读取如 num_classes 等
            ckpt_paths=ckpt_paths,
            ensemble_method=model_cfg["ensemble_method"],
            strict_load=bool(model_cfg["strict_load"]),
            device=device
        )
    except Exception as e:
        print(f"[错误] 构建或加载集成模型失败: {e}")
        return

    # DataParallel（可选）
    if torch.cuda.is_available() and torch.cuda.device_count() > 1 and model_cfg["use_dataparallel"]:
        print("[信息] 使用 DataParallel 进行评估。")
        ensemble = torch.nn.DataParallel(ensemble)

    # -------- 运行评估 --------
    print("\n--- 开始评估（N 折集成） ---")
    evaluator = Evaluator(params, test_loader)

    try:
        # Evaluator 将会调用 model.inference(...)，我们已在 EnsembleWrapper 中实现此接口
        test_acc, test_f1, test_cm, test_wake_f1, test_n1_f1, test_n2_f1, \
            test_n3_f1, test_rem_f1, test_kappa, test_report = evaluator.get_accuracy(ensemble)
    except Exception as e:
        print(f"[错误] 评估阶段出错: {e}")
        return

    # -------- 打印结果 --------
    print(f"\n***************** 测试结果（{params.test_dataset}｜N={len(ckpt_paths)} 集成） *****************")
    print(f"模型类:             {model_cfg['import_path']}.{model_cfg['class_name']}")
    print(f"集成方式:           {model_cfg['ensemble_method']}")
    print(f"权重文件数:         {len(ckpt_paths)}")
    print("-" * 65)
    print(f"测试准确率 (Acc):    {test_acc:.5f}")
    print(f"测试宏 F1 分数:     {test_f1:.5f}")
    print(f"测试 Cohen's Kappa:  {test_kappa:.5f}")
    print("\n混淆矩阵:")
    print(test_cm)
    print("\n各类别 F1 分数:")
    print(f"  Wake: {test_wake_f1:.5f}")
    print(f"  N1:   {test_n1_f1:.5f}")
    print(f"  N2:   {test_n2_f1:.5f}")
    print(f"  N3:   {test_n3_f1:.5f}")
    print(f"  REM:  {test_rem_f1:.5f}")
    print("\n分类报告:")
    print(test_report)
    print("******************************************************************")

    # -------- 保存结果 --------
    results_root = Path(getattr(params, "results_log_dir", "./results"))
    results_root.mkdir(parents=True, exist_ok=True)
    results_output_dir = results_root / "test_results"
    results_output_dir.mkdir(parents=True, exist_ok=True)
    results_file = results_output_dir / f"test_on_{params.test_dataset}_ensemble{len(ckpt_paths)}.txt"
    try:
        with open(results_file, "w", encoding="utf-8") as f:
            f.write(f"数据集测试结果: {params.test_dataset}\n")
            f.write(f"模型类: {model_cfg['import_path']}.{model_cfg['class_name']}\n")
            f.write(f"集成方式: {model_cfg['ensemble_method']}\n")
            f.write(f"权重文件数: {len(ckpt_paths)}\n")
            for i, p in enumerate(ckpt_paths):
                f.write(f"  [{i}] {p}\n")
            f.write("-" * 65 + "\n")
            f.write(f"准确率 (Acc): {test_acc:.5f}\n")
            f.write(f"宏 F1 分数:   {test_f1:.5f}\n")
            f.write(f"Kappa 系数:   {test_kappa:.5f}\n\n")
            f.write("混淆矩阵:\n")
        with open(results_file, "a", encoding="utf-8") as f:
            np.savetxt(f, test_cm, fmt="%d")
            f.write("\n\n各类别 F1 分数:\n")
            f.write(f"  Wake: {test_wake_f1:.5f}\n")
            f.write(f"  N1:   {test_n1_f1:.5f}\n")
            f.write(f"  N2:   {test_n2_f1:.5f}\n")
            f.write(f"  N3:   {test_n3_f1:.5f}\n")
            f.write(f"  REM:  {test_rem_f1:.5f}\n\n")
            f.write("分类报告:\n")
            f.write(str(test_report))
        print(f"\n[信息] 测试结果已保存至: {results_file}")
    except Exception as e:
        print(f"[警告] 保存测试结果到文件失败: {e}")


if __name__ == "__main__":
    main()
