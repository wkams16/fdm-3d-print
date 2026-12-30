import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from io import StringIO, BytesIO
from mpl_toolkits.mplot3d import Axes3D

# ===================== 暗色绘图配置 =====================
plt.rcParams.update({
    "font.sans-serif": ["SimHei", "Microsoft YaHei"],
    "axes.unicode_minus": False,
    "figure.facecolor": "#0e1118",
    "axes.facecolor": "#0e1118",
    "text.color": "#f2f5fa",
    "axes.labelcolor": "#e2e8f0",
    "xtick.color": "#cbd5e1",
    "ytick.color": "#cbd5e1",
    "axes.edgecolor": "#475569",
    "grid.color": "#223047",
    "legend.facecolor": "#161b26",
    "legend.edgecolor": "#334155",
    "legend.labelcolor": "#e2e8f0"
})

st.set_page_config(
    page_title="FDM 多目标工艺响应面平台",
    layout="wide",
    initial_sidebar_state="expanded"
)

# 重点修改：强化侧边栏文字对比度
st.markdown("""
<style>
    .stApp {background-color:#0e1118;}
    [data-testid="stSidebar"] {background-color:#131823;}
    [data-testid="stSidebar"] * {color:#f2f5fa !important;}
    [data-testid="stMetricValue"] {font-size:1.3rem !important; color:#79f0a8 !important;}
    [data-testid="stMetricLabel"] {font-size:0.9rem !important; color:#cbd5e1 !important;}
    .card-safe {background:#132b26; border:1px solid #239f6c; padding:0.6rem; border-radius:0.5rem;}
    .card-warn {background:#302418; border:1px solid #d97706; padding:0.6rem; border-radius:0.5rem;}
    .stButton>button {width:100%;}
</style>
""", unsafe_allow_html=True)

st.title("🔬 FDM 3D打印｜多目标工艺优化与响应面平台")
st.markdown("##### 响应面模型 · 帕累托多目标优化 · 强度-成本权衡")

# 侧边参数区
with st.sidebar:
    st.header("⚙️ 参数控制面板")
    mat_list = ["PLA", "PETG", "ABS", "TPU", "PC", "PA尼龙"]
    mat_sel = st.selectbox("耗材选择", mat_list)

    st.markdown("🎯 优化偏好权重")
    weight_strength = st.slider("偏向力学性能", 0.0, 1.0, 0.6, step=0.05)
    weight_cost = 1.0 - weight_strength

    with st.expander("📌 模型原理说明", expanded=False):
        st.markdown("""
        - 目标1：最大化拉伸强度
        - 目标2：最小化打印耗材成本
        - 约束：温度落在材料合法工艺窗口内
        - 输出：帕累托最优解集 + 权衡推荐工艺点
        - 课程演示经验模型，非工业标定
        """)
    if st.button("🔄 重置参数"):
        st.rerun()

# 材料库
material_lib = {
    "PLA": {
        "name_cn": "聚乳酸 PLA",
        "temp_min": 190, "temp_max": 220,
        "base_speed": 40, "max_str_ref": 48,
        "warning": "受热易软化，不适合高温工况；容易拉丝。",
        "density": 1.24
    },
    "PETG": {
        "name_cn": "PETG 共聚酯",
        "temp_min": 220, "temp_max": 250,
        "base_speed": 35, "max_str_ref": 58,
        "warning": "冷却风量不能过大，容易层间粘结变差。",
        "density": 1.27
    },
    "ABS": {
        "name_cn": "ABS 工程塑料",
        "temp_min": 230, "temp_max": 260,
        "base_speed": 38, "max_str_ref": 62,
        "warning": "极易翘曲，建议封闭仓，气味明显。",
        "density": 1.05
    },
    "TPU": {
        "name_cn": "TPU 热塑性聚氨酯",
        "temp_min": 210, "temp_max": 235,
        "base_speed": 20, "max_str_ref": 22,
        "warning": "柔性耗材送料阻力大，打印速度不宜过快。",
        "density": 1.20
    },
    "PC": {
        "name_cn": "聚碳酸酯 PC",
        "temp_min": 260, "temp_max": 290,
        "base_speed": 32, "max_str_ref": 70,
        "warning": "高温耗材，需要高温喷嘴，吸湿后容易气泡。",
        "density": 1.20
    },
    "PA尼龙": {
        "name_cn": "PA 尼龙",
        "temp_min": 240, "temp_max": 270,
        "base_speed": 35, "max_str_ref": 65,
        "warning": "打印前必须充分烘干，吸水性强。",
        "density": 1.14
    }
}
mat_data = material_lib[mat_sel]
ref_volume = 10

def calc_performance(T, infill):
    mu = (mat_data["temp_min"] + mat_data["temp_max"]) / 2
    sigma = (mat_data["temp_max"] - mat_data["temp_min"]) / 4
    q_temp = np.exp(-((T - mu) / sigma) ** 2)
    q_infill = np.clip(infill / 70, 0.2, 1.05)
    strength = mat_data["max_str_ref"] * q_temp * q_infill
    mass = ref_volume * mat_data["density"] * (infill / 100)
    cost = mass * 0.3
    return strength, cost

# 帕累托寻优
N = 60
T_candidates = np.linspace(mat_data["temp_min"], mat_data["temp_max"], N)
I_candidates = np.linspace(10, 80, N)
candidate_list = []
for t in T_candidates:
    for i in I_candidates:
        s, c = calc_performance(t, i)
        candidate_list.append({"T": t, "I": i, "s": s, "c": c})

def is_dominated(p, all_set):
    for q in all_set:
        if q["s"] >= p["s"] and q["c"] <= p["c"] and (q["s"] > p["s"] or q["c"] < p["c"]):
            return True
    return False
pareto_front = [p for p in candidate_list if not is_dominated(p, candidate_list)]

for p in pareto_front:
    p["score"] = weight_strength * p["s"] / mat_data["max_str_ref"] - weight_cost * p["c"] / 5.0
best_point = max(pareto_front, key=lambda x: x["score"])
rec_temp, rec_infill = best_point["T"], best_point["I"]
rec_speed = mat_data["base_speed"]
rec_layer = 0.20
pred_str, cost_est = calc_performance(rec_temp, rec_infill)
estimated_time_min = round(ref_volume * 60 / (rec_speed * rec_layer * 0.8), 1)

if rec_temp < mat_data["temp_min"] + 5:
    bond_risk = "⚠️ 较高风险：温度偏低，层间融合不足，易分层断裂"
    risk_class = "card-warn"
elif rec_temp > mat_data["temp_max"] - 5:
    bond_risk = "⚠️ 较高风险：温度偏高，容易溢料，表面质量下降"
    risk_class = "card-warn"
else:
    bond_risk = "✅ 低风险：温度处于合适窗口，层间结合预期良好"
    risk_class = "card-safe"

st.info(f"🧪 {mat_data['name_cn']}｜工艺温度区间：{mat_data['temp_min']} ~ {mat_data['temp_max']} ℃")

if st.button("🚀 执行多目标工艺优化", type="primary"):
    with st.spinner("求解帕累托最优解集，构建响应面..."):
        st.divider()
        st.subheader("📋 优化推荐工艺输出卡")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("推荐喷嘴温度", f"{rec_temp:.1f} ℃")
        c2.metric("推荐填充率", f"{rec_infill:.1f} %")
        c3.metric("层厚", f"{rec_layer:.2f} mm")
        c4.metric("打印速度", f"{rec_speed:.1f} mm/s")

        c5, c6, c7 = st.columns(3)
        c5.metric("预测拉伸强度", f"{pred_str:.2f} MPa")
        c6.metric("预估耗材成本", f"{cost_est:.2f} 元")
        c7.metric("预估打印时长", f"{estimated_time_min:.1f} min")

        st.markdown(f'<div class="{risk_class}"><b>层间结合评估：</b>{bond_risk}</div>', unsafe_allow_html=True)
        st.success(f"优化策略：性能权重 {weight_strength:.2f}｜成本权重 {weight_cost:.2f}，材料提示：{mat_data['warning']}")

        col1, col2, col3, col4 = st.columns(4)
        with col1:
            fig1, ax1 = plt.subplots(figsize=(4, 3.2), constrained_layout=True)
            ix = np.linspace(10, 80, 50)
            sx, _ = calc_performance(np.full_like(ix, rec_temp), ix)
            ax1.plot(ix, sx, c="#38bdf8", lw=2.2)
            ax1.scatter(rec_infill, pred_str, c="#fb7185", s=60, zorder=5)
            ax1.set_xlabel("填充率（%）")
            ax1.set_ylabel("预测强度 / MPa")
            ax1.set_title("填充率 - 力学响应曲线")
            ax1.grid(alpha=0.3)
            buf = BytesIO()
            fig1.savefig(buf, format="png", dpi=220, bbox_inches="tight")
            st.pyplot(fig1, use_container_width=True)
            st.download_button("💾 保存该图", buf.getvalue(), "response_curve.png", mime="image/png")

        with col2:
            fig2, ax2 = plt.subplots(figsize=(4, 3.2), constrained_layout=True)
            tx = np.linspace(mat_data["temp_min"], mat_data["temp_max"], 50)
            mu = (mat_data["temp_min"] + mat_data["temp_max"]) / 2
            sigma = (mat_data["temp_max"] - mat_data["temp_min"]) / 4
            q = np.exp(-((tx - mu) / sigma) ** 2)
            ax2.plot(tx, q, c="#4ade80", lw=2.2)
            ax2.scatter(rec_temp, np.exp(-((rec_temp - mu) / sigma) ** 2), c="#22c55e", s=60)
            ax2.set_xlabel("喷嘴温度 / ℃")
            ax2.set_ylabel("成型质量得分")
            ax2.set_title("温度工艺窗口")
            ax2.grid(alpha=0.3)
            buf = BytesIO()
            fig2.savefig(buf, format="png", dpi=220, bbox_inches="tight")
            st.pyplot(fig2, use_container_width=True)
            st.download_button("💾 保存该图", buf.getvalue(), "process_window.png", mime="image/png")

        with col3:
            fig3, ax3 = plt.subplots(figsize=(4, 3.2), constrained_layout=True)
            tg = np.linspace(mat_data["temp_min"], mat_data["temp_max"], 40)
            ig = np.linspace(10, 80, 40)
            Tg, Ig = np.meshgrid(tg, ig)
            Zg, _ = calc_performance(Tg, Ig)
            im = ax3.contourf(Tg, Ig, Zg, cmap="cividis")
            ax3.scatter(rec_temp, rec_infill, c="#fff700", marker="*", s=70)
            ax3.set_xlabel("温度 / ℃")
            ax3.set_ylabel("填充率 / %")
            ax3.set_title("双因素响应面")
            cbar = fig3.colorbar(im, ax=ax3)
            cbar.set_label("强度 / MPa", fontsize=8)
            buf = BytesIO()
            fig3.savefig(buf, format="png", dpi=220, bbox_inches="tight")
            st.pyplot(fig3, use_container_width=True)
            st.download_button("💾 保存该图", buf.getvalue(), "heatmap_response.png", mime="image/png")

        with col4:
            fig4, ax4 = plt.subplots(figsize=(4, 3.2), constrained_layout=True)
            fs = [p["s"] for p in pareto_front]
            fc = [p["c"] for p in pareto_front]
            ax4.scatter(fc, fs, c="#fbbf24", s=20, label="帕累托前沿")
            ax4.scatter(cost_est, pred_str, c="#ff4757", marker="*", s=70, label="推荐工艺点")
            ax4.set_xlabel("耗材成本 / 元")
            ax4.set_ylabel("预测强度 / MPa")
            ax4.set_title("强度-成本权衡")
            ax4.legend(fontsize=8)
            ax4.grid(alpha=0.3)
            buf = BytesIO()
            fig4.savefig(buf, format="png", dpi=220, bbox_inches="tight")
            st.pyplot(fig4, use_container_width=True)
            st.download_button("💾 保存该图", buf.getvalue(), "pareto_front.png", mime="image/png")

        st.subheader("3D 响应曲面可视化")
        fig5 = plt.figure(figsize=(7, 4), constrained_layout=True)
        ax5 = fig5.add_subplot(111, projection="3d")
        tg = np.linspace(mat_data["temp_min"], mat_data["temp_max"], 30)
        ig = np.linspace(10, 80, 30)
        Tg, Ig = np.meshgrid(tg, ig)
        Zg, _ = calc_performance(Tg, Ig)
        surf = ax5.plot_surface(Tg, Ig, Zg, cmap="cividis", alpha=0.72)
        ax5.scatter(rec_temp, rec_infill, pred_str, c="#ff4757", s=80, zorder=10)
        ax5.set_xlabel("温度 / ℃")
        ax5.set_ylabel("填充率 / %")
        ax5.set_zlabel("预测强度 / MPa")
        ax5.set_title("温度-填充率-强度三维响应面")
        cbar = fig5.colorbar(surf, ax=ax5, shrink=0.6, aspect=10)
        cbar.set_label("强度 / MPa")
        buf = BytesIO()
        fig5.savefig(buf, format="png", dpi=220, bbox_inches="tight")
        st.pyplot(fig5, use_container_width=True)
        st.download_button("💾 保存3D曲面图", buf.getvalue(), "3d_surface.png", mime="image/png")

        report = StringIO()
        report.write("===== FDM 多目标工艺优化报告 =====\n")
        report.write(f"材料：{mat_data['name_cn']}\n")
        report.write(f"性能权重：{weight_strength:.2f}｜成本权重：{weight_cost:.2f}\n")
        report.write(f"推荐喷嘴温度：{rec_temp:.1f} ℃\n")
        report.write(f"推荐填充率：{rec_infill:.1f} %\n")
        report.write(f"层厚：{rec_layer:.2f} mm\n")
        report.write(f"打印速度：{rec_speed:.1f} mm/s\n")
        report.write(f"预测拉伸强度：{pred_str:.2f} MPa\n")
        report.write(f"预估耗材成本：{cost_est:.2f} 元\n")
        report.write(f"预估打印时长：{estimated_time_min:.1f} min\n")
        report.write(f"层间结合风险评估：{bond_risk}\n")
        report.write(f"材料备注：{mat_data['warning']}\n")
        report.write("==================================\n")
        st.download_button("📥 导出完整工艺报告", report.getvalue(), file_name="fdm_report.txt")

st.divider()
st.subheader("📊 各材料极限力学性能对比")
names = [material_lib[k]["name_cn"] for k in material_lib]
maxs = [material_lib[k]["max_str_ref"] for k in material_lib]
fig_bar, ax_bar = plt.subplots(figsize=(10, 3), constrained_layout=True)
bars = ax_bar.bar(names, maxs, color="#3b82f6")
ax_bar.set_ylabel("极限参考强度 / MPa")
ax_bar.tick_params(axis="x", rotation=25, labelsize=9)
for bar in bars:
    h = bar.get_height()
    ax_bar.text(bar.get_x() + bar.get_width() / 2, h + 1, f"{h}", ha="center", fontsize=9, color="#f2f5fa")
st.pyplot(fig_bar, use_container_width=True)

st.caption("课程创新项目｜FDM多目标工艺优化｜响应面 + 帕累托前沿演示系统")
