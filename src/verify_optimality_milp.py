# -*- coding: utf-8 -*-
"""
verify_optimality_milp.py
-------------------------
Kiểm chứng độc lập bằng Quy hoạch nguyên tuyến tính (MILP — scipy.optimize.milp):
Giải chính xác bài toán điều chuyển tồn kho 1 kỳ cho từng sản phẩm (SKU) trên
hàm mục tiêu dự báo ở cả 3 kịch bản (NORMAL, FLASH_SALE, SURGE), rồi đối chiếu
với nghiệm của Greedy và KLA–LS (5 seeds: 42..46).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Tuple

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
DATA_DIR = PROJECT_ROOT / "data"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from greedy import solve_greedy
from local_search import solve_kla_ls
from simulator import ProblemInstance, compute_objective_from_demand, load_problem_instance


def solve_sku_milp_exact(inst: ProblemInstance, k: int) -> Tuple[float, bool]:
    """Giải chính xác bài toán tối ưu số nguyên cho 1 SKU trên hàm mục tiêu dự báo."""
    S = inst.n_stores
    pairs = [(i, j) for i in range(S) for j in range(S) if i != j]
    nx = len(pairs)
    # Biến: x (nx cung nguyên >= 0), shortage (S biến liên tục >= 0), leftover (S biến liên tục >= 0)
    n = nx + 2 * S

    c = np.zeros(n, dtype=float)
    for idx, (i, j) in enumerate(pairs):
        c[idx] = float(inst.transfer_cost[i, j])
    c[nx : nx + S] = float(inst.shortage_penalty)
    c[nx + S : nx + 2 * S] = float(inst.leftover_cost)

    I0 = inst.initial_inventory[:, k].astype(float)
    D = inst.forecast_demand[:, k].astype(float)
    M = inst.max_surplus_send[:, k].astype(float)
    cap = inst.capacity[:, k].astype(float)

    A_ub, b_ub = [], []
    for s in range(S):
        inflow = np.zeros(n, dtype=float)
        outflow = np.zeros(n, dtype=float)
        for idx, (i, j) in enumerate(pairs):
            if j == s:
                inflow[idx] = 1.0
            if i == s:
                outflow[idx] = 1.0
        net = inflow - outflow  # I_after = I0 + net @ x

        # 1. Tổng xuất <= max_surplus_send
        A_ub.append(outflow)
        b_ub.append(M[s])
        # 2. Tồn sau chuyển <= capacity
        A_ub.append(net)
        b_ub.append(cap[s] - I0[s])
        # 3. Tồn sau chuyển >= 0
        A_ub.append(-net)
        b_ub.append(I0[s])
        # 4. shortage >= D - I_after
        row_s = -net.copy()
        row_s[nx + s] = -1.0
        A_ub.append(row_s)
        b_ub.append(I0[s] - D[s])
        # 5. leftover >= I_after - D
        row_l = net.copy()
        row_l[nx + S + s] = -1.0
        A_ub.append(row_l)
        b_ub.append(D[s] - I0[s])

    integrality = np.zeros(n, dtype=int)
    integrality[:nx] = 1

    res = milp(
        c=c,
        integrality=integrality,
        bounds=Bounds(0.0, np.inf),
        constraints=LinearConstraint(np.asarray(A_ub), -np.inf, np.asarray(b_ub)),
    )
    return float(res.fun), bool(res.success)


def main() -> None:
    print("=== KIỂM CHỨNG NGHIỆM TỐI ƯU SỐ NGUYÊN (MILP) VS GREEDY & KLA–LS ===")
    for scen in ("NORMAL", "FLASH_SALE", "SURGE"):
        inst = load_problem_instance(DATA_DIR, scen)
        milp_total = 0.0
        for k in range(inst.n_items):
            opt_k, ok = solve_sku_milp_exact(inst, k)
            if not ok:
                raise RuntimeError(f"MILP thất bại ở kịch bản {scen}, SKU {k}.")
            milp_total += opt_k

        x_greedy, _ = solve_greedy(inst)
        greedy_obj = float(compute_objective_from_demand(x_greedy, inst, inst.forecast_demand)["total_cost"])

        kla_ls_objs = []
        for seed in (42, 43, 44, 45, 46):
            x_kl, _ = solve_kla_ls(inst, pop_size=15, max_iter=35, seed=seed, ls_every=10)
            kla_ls_objs.append(
                float(compute_objective_from_demand(x_kl, inst, inst.forecast_demand)["total_cost"])
            )

        assert abs(greedy_obj - milp_total) < 1e-6, f"Greedy lệch MILP ở {scen}: {greedy_obj} vs {milp_total}"
        assert all(abs(v - milp_total) < 1e-6 for v in kla_ls_objs), (
            f"KLA-LS lệch MILP ở {scen}: {kla_ls_objs} vs {milp_total}"
        )

        print(
            f"  [PASS] {scen:10s} | MILP = {milp_total:8.2f} USD "
            f"| Greedy = {greedy_obj:8.2f} USD | KLA–LS (5 seeds) = {sorted(set(round(v, 2) for v in kla_ls_objs))}"
        )

    print("=== XÁC NHẬN: GREEDY & KLA–LS ĐẠT CHÍNH XÁC 100% NGHIỆM TỐI ƯU TOÀN CỤC (TRÊN DỰ BÁO) ===")


if __name__ == "__main__":
    main()
