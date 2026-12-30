import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# ==========================================
# 1. Model parameters
# ==========================================

kappa = 5       # 海气耦合强度（唯一主动改变的参数）
tau = 0.65      # 海洋反馈延迟（年）
b = 1.0         # 季节性外部驱动振幅

years = 40      # 模拟40年
dt = 0.02       # 最大积分步长

# ==========================================
# 2. Initial history — Equation (7)
# ==========================================

# 在模拟开始之前，假设 h(t) = 1
# 对所有 -tau <= t <= 0 成立
past = lambda t: [1.0]

# 储存时间和温跃层深度异常
t = [0.0]
h = [1.0]

# ==========================================
# 3. Numerical simulation — Equation (6)
# ==========================================

# 将整个模拟时间分成长度为 tau 的区间
# 使用 Method of Steps 求解延迟微分方程

for i in range(int(np.ceil(years / tau))):

    start = i * tau
    end = min((i + 1) * tau, years)

    def model(time, y):

        # 获取 tau 年之前的状态
        h_delay = past(time - tau)[0]

        # Delayed negative feedback
        feedback = -np.tanh(kappa * h_delay)

        # Seasonal forcing
        forcing = b * np.cos(2 * np.pi * time)

        # Equation (6)
        dhdt = feedback + forcing

        return [dhdt]

    # 使用 Runge-Kutta 方法进行数值积分
    sol = solve_ivp(
        model,
        (start, end),
        [h[-1]],
        method="RK45",
        dense_output=True,
        max_step=dt,
        rtol=1e-9,
        atol=1e-11
    )

    if not sol.success:
        raise RuntimeError(sol.message)

    # 保存当前区间的解，供下一个区间查询历史状态
    past = sol.sol

    # 储存计算结果，避免重复记录区间端点
    t.extend(sol.t[1:])
    h.extend(sol.y[0, 1:])

# 转换为 NumPy array
t = np.array(t)
h = np.array(h)

# ==========================================
# 4. Visualisation
# ==========================================

plt.figure(figsize=(14, 4))

plt.plot(t, h, color="navy", linewidth=1.2)

plt.axhline(0, color="gray", linestyle="--", alpha=0.5)

plt.xlabel("Time (years)")
plt.ylabel("Thermocline depth anomaly h(t)")

plt.title(
    f"ENSO Delayed Oscillator "
    f"(κ={kappa}, τ={tau}, b={b})"
)

plt.xlim(0, years)
plt.grid(alpha=0.2)
plt.tight_layout()
plt.show()