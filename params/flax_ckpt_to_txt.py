"""
flax_ckpt_to_json.py
====================
將 Flax checkpoint 的 params 匯出為 JSON 格式，
方便 C++ / FPGA 端讀取。

使用方式：
    python flax_ckpt_to_json.py \
        --ckpt_dir  /path/to/checkpoint \
        --output    params.json \
        [--dtype     float32] \
        [--indent    2]

支援格式：
    - orbax / flax.training.checkpoints (msgpack) checkpoint
    - 純 msgpack bytes 檔案 (.msgpack)
    - 任何可被 flax.serialization.from_bytes 解析的格式
"""

import argparse
import json
import os
import sys
from pathlib import Path
from flax.training import checkpoints
import ml_collections
import numpy as np
import qwix
import logging
import jax
import jax.numpy as jnp
import pprint
from scenic.projects.vivit import model as vivit_model_lib
import jaxpr_graph as jaxpr_graph
from jax import core
from graphviz import Digraph
import itertools
from scenic.common_lib import debug_utils

DEBUG = False

# ── 相依套件檢查 ─────────────────────────────────────────────────────────────

def _require(pkg: str, pip_name: str | None = None):
    import importlib
    try:
        return importlib.import_module(pkg)
    except ImportError:
        pip_name = pip_name or pkg
        print(f"[ERROR] 找不到套件 '{pkg}'，請先執行：pip install {pip_name}", file=sys.stderr)
        sys.exit(1)


# ── NumPy → JSON 可序列化型別 ─────────────────────────────────────────────────

class NumpyEncoder(json.JSONEncoder):
    """將 numpy 陣列 / 純量轉成 JSON 可接受的 Python 型別。"""

    def default(self, obj):
        if isinstance(obj, np.ndarray):
            return {
                "__ndarray__": True,
                "dtype":       str(obj.dtype),
                "shape":       list(obj.shape),
                "data":        obj.tolist(),      # 巢狀 Python list
            }
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        return super().default(obj)


# ── 遞迴轉型 (dtype 轉換 + jax → numpy) ──────────────────────────────────────

def _to_numpy(tree, target_dtype: str | None):
    """
    遞迴走訪 param 樹，把每個 leaf 轉成指定 dtype 的 numpy array。
    支援 jax.numpy 陣列、numpy 陣列、Python 純量。
    """
    if isinstance(tree, dict):
        return {k: _to_numpy(v, target_dtype) for k, v in tree.items()}
    if isinstance(tree, (list, tuple)):
        converted = [_to_numpy(v, target_dtype) for v in tree]
        return type(tree)(converted)

    # --- leaf ---
    try:
        arr = np.array(tree)            # jax array → numpy
    except Exception:
        return tree                     # 無法轉換就原樣保留

    if target_dtype:
        arr = arr.astype(target_dtype)
    return arr


# ── Checkpoint 載入 ───────────────────────────────────────────────────────────

def load_orbax(ckpt_dir: Path):
    """使用 orbax.checkpoint 讀取 (Flax >= 0.7 預設格式)。"""
    orbax = _require("orbax.checkpoint", "orbax-checkpoint")
    checkpointer = orbax.checkpoint.PyTreeCheckpointer()
    params = checkpointer.restore(str(ckpt_dir))
    return params


def load_flax_legacy(ckpt_dir: Path):
    """使用 flax.training.checkpoints 讀取舊式 msgpack checkpoint。"""
    flax_train = _require("flax.training.checkpoints", "flax")
    # restore_checkpoint 回傳 state 或 params dict
    restored = flax_train.restore_checkpoint(str(ckpt_dir), target=None)
    return restored


def load_msgpack_bytes(ckpt_path: Path):
    """直接讀取單一 .msgpack 檔案，使用 flax.serialization。"""
    flax_serial = _require("flax.serialization", "flax")
    with open(ckpt_path, "rb") as f:
        raw = f.read()
    params = flax_serial.from_bytes(None, raw)
    return params


def _auto_load(ckpt_path: Path):
    """自動偵測格式並載入。"""
    if ckpt_path.is_dir():
        # 先嘗試 orbax，再 fallback 到 legacy
        try:
            print("[INFO] 嘗試以 orbax 格式載入 …")
            params = load_orbax(ckpt_path)
            print("[INFO] orbax 載入成功。")
            return params
        except Exception as e1:
            print(f"[WARN] orbax 失敗 ({e1})，改用 flax legacy …")
            try:
                params = load_flax_legacy(ckpt_path)
                print("[INFO] flax legacy 載入成功。")
                return params
            except Exception as e2:
                print(f"[ERROR] 兩種格式都失敗：{e2}", file=sys.stderr)
                sys.exit(1)
    elif ckpt_path.suffix in (".msgpack", ".bin", ""):
        print("[INFO] 嘗試以 msgpack bytes 格式載入 …")
        try:
            params = load_msgpack_bytes(ckpt_path)
            print("[INFO] msgpack 載入成功。")
            return params
        except Exception as e:
            print(f"[ERROR] msgpack 載入失敗：{e}", file=sys.stderr)
            sys.exit(1)
    else:
        print(f"[ERROR] 不支援的檔案格式：{ckpt_path}", file=sys.stderr)
        sys.exit(1)


# ── 資訊摘要 ──────────────────────────────────────────────────────────────────

# def _print_summary(tree, prefix: str = ""):
#     """印出每個 leaf 的名稱、shape、dtype。"""
#     if isinstance(tree, dict):
#         for k, v in tree.items():
#             _print_summary(v, f"{prefix}/{k}" if prefix else k)
#     elif isinstance(tree, np.ndarray):
#         print(f"  {prefix:60s}  shape={str(tree.shape):20s}  dtype={tree.dtype}")
#     else:
#         print(f"  {prefix:60s}  (非陣列型別: {type(tree).__name__})")
def _print_summary(tree, prefix: str = "", w_mode = False, dir_path:str = "./params_txt", mode = 0):

    base_dir = Path(dir_path)
    """
    印出每個 leaf 的名稱、shape、dtype、參數量與分布統計，
    並回傳此節點下總參數量。
    """
    if isinstance(tree, dict):
        subtotal = 0
        for k, v in tree.items():
            child_prefix = f"{prefix}/{k}" if prefix else k
            subtotal += _print_summary(v, child_prefix, w_mode = w_mode, dir_path = dir_path, mode = mode)

        if prefix:
            print(f"[SUM] {prefix:60s}  params={subtotal:,}")
        return subtotal

    elif isinstance(tree, np.ndarray):
        n_params = tree.size

        # 空陣列處理
        if n_params == 0:
            print(
                f"  {prefix:60s}  shape={str(tree.shape):20s}  "
                f"dtype={str(tree.dtype):10s}  params=0  (empty)"
            )
            return 0

        if (w_mode is True):
            if (mode == 1):
                base_dir = Path("./params_txt_1" + dir_path)
                prefix = prefix.replace("/", "_")
                output_file = base_dir / f"{prefix}.txt"
            else:
                safe_prefix = prefix.replace("/", os.sep)
                output_file = base_dir / f"{safe_prefix}.txt"
            
            # 2. 建立目錄
            output_file.parent.mkdir(parents=True, exist_ok=True)
            
            print(f"Processing: {output_file}")
            
            x = tree.flatten().tolist()
            with open(output_file, "w") as f:
                for i in range(len(x)):
                    if (i % 64 == 0 and i != 0):
                        f.write("\n")
                    f.write(f"{x[i]} ")

            return 0
            

        # 轉成 float64 做統計，避免整數/低精度誤差
        x = tree.astype(np.float64, copy=False).ravel()

        mean = x.mean()
        std = x.std()
        vmin = x.min()
        vmax = x.max()
        abs_mean = np.abs(x).mean()
        zero_ratio = (x == 0).mean()

        print(
            f"  {prefix:100s}  "
            f"shape={str(tree.shape):>20s}  "
            f"dtype={str(tree.dtype):>10s}  "
            f"params={n_params:>12,d}  "
            f"mean={mean:>12.6e}  "
            f"std={std:>12.6e}  "
            f"min={vmin:>12.6e}  "
            f"max={vmax:>12.6e}  "
            f"|x|mean={abs_mean:>12.6e}  "
            f"zero%={zero_ratio*100:>7.2f}"
        )
        
        
        return n_params

    else:
        print(f"  {prefix:60s}  (非陣列型別: {type(tree).__name__})")
        return 0

# --- quantization -------------------
# TODO: 可以讀取quant params
def quantize_vivit_params(flax_model, params, model_state):
    try:
        params = jax.tree_util.tree_map(jnp.asarray, params)
        dummy_input = jnp.zeros((1, 32, 224, 224, 3))
        rng = jax.random.PRNGKey(0)

        rules = [
            qwix.QuantizationRule(
                module_path=".*(Dense|query|key|value|out).*",
                weight_qtype="int8",
                act_qtype="int8", 
            )
        ]

        # 1. 建立 PTQ 模型
        ptq_model = qwix.quantize_model(flax_model, qwix.PtqProvider(rules))
        print("----- check ptq-model -----------------")
        # print(ptq_model.tabulate(
        #     jax.random.PRNGKey(0),
        #     dummy_input,
        #     train=False,
        #     depth=None,          # None = 展開所有層
        #     console_kwargs={'width': 120}
        # ))

        print("-------------- check end --------------")
        # 2. 【核心修正】使用 partial 固定住 train=False，避免 Tracer 報錯
        from functools import partial
        init_fn = partial(ptq_model.init, train=False)

        # 3. 取得抽象結構
        logging.info("正在提取量化參數結構 (使用 eval_shape)...")
        # 這裡不再傳入 train=False，因為已經在 partial 裡綁定了
        abstract_variables = jax.eval_shape(init_fn, rng, dummy_input)
        abs_ptq_params = abstract_variables['params']

        # 4. 執行量化轉換
        quant_params = qwix.quantize_params(params, abs_ptq_params)

        logging.info("✅ Qwix PTQ 流程轉換成功！")
        return quant_params, ptq_model

    except Exception as e:
        logging.error(f"❌ Quantization failed: {e}")
        return params

# ---------- for debugging ----------------

def log_to_file(message, filepath="log.txt", mode="w"):
    """
    將訊息寫入文字檔，支援任意物件、dict、list、array 等
    """
    with open(filepath, mode, encoding="utf-8") as f:
        if isinstance(message, str):
            f.write(message + "\n")
        else:
            f.write(pprint.pformat(message) + "\n")

# ── 主程式 ────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="將 Flax checkpoint params 匯出成 JSON"
    )
    parser.add_argument(
        "--ckpt_dir", required=True,
        help="checkpoint 目錄或 .msgpack 檔案路徑"
    )
    parser.add_argument(
        "--output", default="params.json",
        help="輸出 JSON 檔案路徑 (預設: params.json)"
    )
    parser.add_argument(
        "--dtype", default=None,
        choices=["float32", "float16", "bfloat16", "int8", "int16", "int32"],
        help="強制轉換所有參數到指定 dtype（不指定則保留原始型別）"
    )
    parser.add_argument(
        "--indent", type=int, default=2,
        help="JSON 縮排空格數 (0 = 緊湊格式，預設: 2)"
    )
    parser.add_argument(
        "--params_key", default=None,
        help="若 checkpoint 包含完整訓練狀態，指定 params 所在的 key，"
             "例如 'params' 或 'model'（預設: 自動偵測）"
    )
    parser.add_argument(
        "--summary", action="store_true",
        help="印出所有參數的 shape/dtype 摘要後結束，不寫出 JSON"
    )
    parser.add_argument(
        "--quant", default=False,
        help="是否進行量化 (預設: False)"
    )
    args = parser.parse_args()

    ckpt_path = Path(args.ckpt_dir)
    if not ckpt_path.exists():
        print(f"[ERROR] 路徑不存在：{ckpt_path}", file=sys.stderr)
        sys.exit(1)

    # 載入
    restored = _auto_load(ckpt_path)

    is_quant = (args.quant in [True, "true", "1", "yes"])
    if (is_quant):
        config = ml_collections.ConfigDict({
            'model_name': 'vivit_classification',
            'num_classes': 400, #label_manager.num_classes(),
            'model': ml_collections.ConfigDict()
        })
        config.model.hidden_size = 768
        config.model.attention_config = ml_collections.ConfigDict()
        config.model.attention_config.type = 'factorized_encoder'
        config.model.patches = ml_collections.ConfigDict()
        config.model.spatial_transformer = ml_collections.ConfigDict()
        config.model.spatial_transformer.num_heads = 12
        config.model.spatial_transformer.mlp_dim = 3072
        config.model.spatial_transformer.num_layers = 12
        config.model.temporal_transformer = ml_collections.ConfigDict()
        config.model.temporal_transformer.num_heads = 12
        config.model.temporal_transformer.mlp_dim = 3072
        config.model.temporal_transformer.num_layers = 12
        config.model.representation_size = None
        config.model.classifier = 'token'
        config.model.attention_dropout_rate = 0.1
        config.model.dropout_rate = 0.1
        config.model_dtype_str = 'float32'
        config.model.temporal_encoding_config = ml_collections.ConfigDict()
        config.model.temporal_encoding_config.method = '3d_conv'
        config.model.patches.size = (16, 16, 2)
        config.model.temporal_encoding_config.kernel_init_method = 'central_frame_initializer'
        # Applies when temporal_encoding_config.method='temporal_sampling'
        config.model.temporal_encoding_config.n_sampled_frames = 16  # Unused here.
        
        flax_model = vivit_model_lib.get_model_cls(config.model_name)(
            config, {'num_classes': config.num_classes}).flax_model

        ptq_params, ptq_model = quantize_vivit_params(flax_model, restored['params'], {})
        log_to_file(ptq_params, filepath="ptq_params.txt", mode="w")
        print("------------ ptq_params --------------")
        print(ptq_params.keys())
        print(ptq_params['SpatialTransformer']['encoderblock_0']['MlpBlock_0']['Dense_0'].keys())
        print(ptq_params['SpatialTransformer']['encoderblock_0']['MlpBlock_0']['Dense_0']['kernel'])
        print(ptq_params['SpatialTransformer']['encoderblock_0']['MlpBlock_0']['Dense_0']['kernel'].array.qvalue)
        print("-------------- end -------------------- ")
        
        print(" ---------- check computation graph -----------")
        def forward(params):
            variables = {'params': params}
            dummy_input = jnp.zeros((1, 32, 224, 224, 3))
            return ptq_model.apply(variables, dummy_input, train=False)
        jaxpr = jax.make_jaxpr(forward)(ptq_params)
        #print(jaxpr)
        log_to_file(jaxpr, filepath="jaxpr.txt", mode="w")
        graph = jaxpr_graph._jaxpr_graph(jaxpr)
        # graph.render("computation_graph", format="png", cleanup=True)
        # print(graph.source)
        print("-----------------------------------------------")

        # 取代原本的 params
        def replace_params(tree, new_value):
            if isinstance(tree, dict):
                if (DEBUG):
                    print(f"Replacing dict at {tree.keys()} with new_value keys {new_value.keys()}")
                return {k: replace_params(v, new_value[k]) for k, v in tree.items()}
            else:
                #print(new_value.keys())
                if hasattr(new_value, 'array') and hasattr(new_value.array, 'qvalue'):
                    #print(new_value.array.keys())
                    new_value = {'qvalue': new_value.array.qvalue, 'scale': new_value.array.scale}
                    #'zero_point': new_value.array.zero_point,
                    #'channelwise_axes': new_value.how.channelwise_axes, 'calibration_method': new_value.how.calibration_method}
                    return new_value # 替換成量化後的 qvalue
                return new_value  # 替換成量化後的 qvalue
        restored['params'] = replace_params(restored['params'], ptq_params)

        #restored['params'] = ptq_params  # 直接替換整個 params，因為 ptq_params 已經是完整結構了

    # 擷取 params（若 checkpoint 包含完整 train state）
    # TODO: 新增可以更深入的key visit --> Done!!!
    if args.params_key:
        if '/' in args.params_key:
            params_key = args.params_key.split('/')
            for k in params_key:
                if k not in restored:
                    print(f"[ERROR] key '{k}' 不存在於 checkpoint。"
                          f"可用 keys: {list(restored.keys())}", file=sys.stderr)
                    sys.exit(1)
                restored = restored[k]
            params = restored
        elif args.params_key not in restored:
            print(f"[ERROR] key '{args.params_key}' 不存在於 checkpoint。"
                  f"可用 keys: {list(restored.keys())}", file=sys.stderr)
            sys.exit(1)
        else:
            params = restored[args.params_key]
    elif isinstance(restored, dict) and "params" in restored:
        print("[INFO] 偵測到 'params' key，自動擷取。")
        params = restored["params"]
    else:
        params = restored   # 整個 restored 就是 params

    # 轉換為 numpy
    print(f"[INFO] 轉換為 numpy (dtype={args.dtype or '原始型別'}) …")
    params_np = _to_numpy(params, args.dtype)

    # 摘要模式
    if args.summary:
        print("\n─── 參數摘要 ───────────────────────────────────────────────────────")
        _print_summary(params_np)
        return

    # 輸出 txt
    dir_path_ =  args.params_key
    _print_summary(params_np, w_mode = True, dir_path = dir_path_, mode = 1)

    print("[OK] 完成！")
    print()
    print("─── 參數摘要 ───────────────────────────────────────────────────────")
    _print_summary(params_np)


if __name__ == "__main__":
    main()

"""
# 轉成 float32（FPGA 常用）
python flax_ckpt_to_json.py --ckpt_dir /users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490_0323 --output params.json --dtype float32

# 先看 summary，確認結構正確後再輸出
python flax_ckpt_to_txt.py --ckpt_dir /users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490_0323 --summary

# checkpoint 是完整 train state，手動指定 params key
python flax_ckpt_to_json.py --ckpt_dir /users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490_0323 --params_key params/SpatialTransformer/encoderblock_0 --output params.json

# checkpoint 是完整 train state，手動指定 params key with quantization
python flax_ckpt_to_json.py --ckpt_dir /users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490_0323 --params_key params/SpatialTransformer/encoderblock_0 --output params.json --quant true --indent 3


# 緊湊格式（檔案較小）
python flax_ckpt_to_json.py --ckpt_dir /users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490_0323 --output params.json --indent 0


python flax_ckpt_to_txt.py \
      --ckpt_dir /users/undergraduate/rjchen25/scenic-vivit/train/checkpoints/checkpoint_3596490_0323 \
      --params_key params/cls_TemporalTransformer \
      --output ./cls_TemporalTransformer \
      --quant true
"""