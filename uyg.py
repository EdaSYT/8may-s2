import streamlit as st
import pandas as pd
from ortools.sat.python import cp_model

# Streamlit Sayfa Ayarları
st.set_page_config(layout="wide", page_title="Hattı Dengeleme Optimizasyonu")
st.title("🏭 Montaj Hattı Dengeleme & Operatör Atama Sistemi")
st.markdown("Google OR-Tools CP-SAT Solver kullanarak hassas optimizasyon.")

# =========================================================
# SABİT VERİLER (Sizin verileriniz)
# =========================================================
I = range(1, 64)
J = range(1, 37)
W = range(1, 37)

t_raw = {
    1: 2.43,  2: 9.79,  3: 2.12,  4: 9.92,  5: 4.66,  6: 11.58,
    7: 1.01,  8: 1.44,  9: 9.66, 10: 10.30, 11: 0.49, 12: 7.13,
    13: 7.18, 14: 2.44, 15: 3.58, 16: 4.90, 17: 3.21, 18: 7.78,
    19: 11.27, 20: 11.35, 21: 0.80, 22: 3.31, 23: 9.83, 24: 0.80,
    25: 4.61, 26: 5.20, 27: 11.89, 28: 6.30, 29: 13.32, 30: 0.98,
    31: 14.20, 32: 6.13, 33: 0.98, 34: 14.49, 35: 3.14, 36: 12.12,
    37: 1.07, 38: 5.14, 39: 5.63, 40: 0.57, 41: 10.13, 42: 0.90,
    43: 1.39, 44: 1.43, 45: 0.51, 46: 10.74, 47: 5.65, 48: 7.38,
    49: 1.71, 50: 15.09, 51: 7.31, 52: 6.93, 53: 10.72, 54: 1.31,
    55: 6.45, 56: 2.39, 57: 0.89, 58: 11.06, 59: 8.02, 60: 6.48,
    61: 3.13, 62: 0.53, 63: 7.74
}

SCALE = 100
t = {i: int(round(t_raw[i] * SCALE)) for i in t_raw}
P = [(i, i + 1) for i in range(1, 63)]
d = {j: {k: 2 * abs(j - k) for k in J} for j in J}
BIG_M = sum(t.values())

# =========================================================
# YAN MENÜ AYARLARI
# =========================================================
with st.sidebar:
    st.header("⚙️ Ayarlar")
    L = st.number_input("Maksimum Yürüme Mesafesi (L)", value=4)
    D = st.number_input("Hedef Üretim Miktarı (D)", value=32)
    T = st.number_input("Vardiya Süresi (dk)", value=510)
    U_MAX = st.slider("Maks. Operatör Doluluğu", 0.1, 1.0, 1.0)
    
    st.markdown("---")
    # Colab değerlerini yakalamak için hedef operatörü buradan seçiyoruz
    target_workers = st.slider("Hesaplanacak Operatör Sayısı", 1, 36, 29)
    run_button = st.button(f"🚀 {target_workers} Operatör Senaryosunu Çöz")

# =========================================================
# MODEL ÇÖZÜM FONKSİYONU
# =========================================================
def solve_model(exact_workers):
    model = cp_model.CpModel()
    
    # Karar Değişkenleri
    x = {(i, j): model.NewBoolVar(f'x_{i}_{j}') for i in I for j in J}
    y = {(w, j): model.NewBoolVar(f'y_{w}_{j}') for w in W for j in J}
    z = {w: model.NewBoolVar(f'z_{w}') for w in W}
    s = {j: model.NewBoolVar(f's_{j}') for j in J}
    l = {j: model.NewIntVar(0, BIG_M, f'l_{j}') for j in J}
    q = {(w, j): model.NewIntVar(0, BIG_M, f'q_{w}_{j}') for w in W for j in J}
    C = model.NewIntVar(0, BIG_M, 'C')

    # Kısıtlar
    for i in I: model.Add(sum(x[i, j] for j in J) == 1)
    for i, h in P: model.Add(sum(j * x[i, j] for j in J) <= sum(j * x[h, j] for j in J))
    for j in J: model.Add(l[j] == sum(t[i] * x[i, j] for i in I))
    for j in J: model.Add(sum(y[w, j] for w in W) == s[j])
    for i in I:
        for j in J: model.Add(x[i, j] <= s[j])
    for j in J: model.Add(sum(x[i, j] for i in I) >= s[j])
    for j in range(1, len(J)): model.Add(s[j] >= s[j + 1])
    for w in W:
        for j in J: model.Add(y[w, j] <= z[w])
    for w in range(1, len(W)): model.Add(z[w] >= z[w + 1])
    
    # Operatör Yükü ve Çevrim Süresi Bağlantısı
    for w in W:
        for j in J:
            model.Add(q[w, j] <= l[j])
            model.Add(q[w, j] <= BIG_M * y[w, j])
            model.Add(q[w, j] >= l[j] - BIG_M * (1 - y[w, j]))
            
    for w in W: model.Add(sum(q[w, j] for j in J) <= C)
    for j in J: model.Add(l[j] <= C)
    
    # Kapasite ve Yürüme Kısıtları
    for w in W:
        model.Add(D * sum(q[w, j] for j in J) <= int(round(U_MAX * T * SCALE)))
    for w in W:
        for j in J:
            for k in J:
                if j < k and d[j][k] > L: model.Add(y[w, j] + y[w, k] <= 1)
    
    # Sabit Operatör Sayısı (Colab gibi davranması için)
    model.Add(sum(z[w] for w in W) == exact_workers)

    model.Minimize(C)
    
    solver = cp_model.CpSolver()
    # Süreyi 60 saniyeye çıkardık (Colab kalitesi için)
    solver.parameters.max_time_in_seconds = 60.0 
    solver.parameters.num_search_workers = 4 # Streamlit Cloud için ideal
    
    status = solver.Solve(model)

    if status in [cp_model.OPTIMAL, cp_model.FEASIBLE]:
        C_val = solver.Value(C) / SCALE
        return {
            "C": C_val,
            "reachable": T / C_val if C_val > 0 else 0,
            "ops_of_station": {j: [i for i in I if solver.Value(x[i, j]) == 1] for j in J},
            "stations_of_worker": {w: [j for j in J if solver.Value(y[w, j]) == 1] for w in W},
            "worker_U": {w: 100 * ((D / T) * (sum(solver.Value(q[w, j]) for j in J) / SCALE)) for w in W}
        }
    return None

# =========================================================
# SONUÇ GÖSTERİMİ
# =========================================================
if run_button:
    with st.spinner(f"{target_workers} operatör için en iyi çözüm aranıyor... (Max 60sn)"):
        res = solve_model(target_workers)
        
        if res:
            st.success(f"🎯 Çözüm Bulundu! (Operatör: {target_workers})")
            
            c1, c2, c3 = st.columns(3)
            c1.metric("Çevrim Süresi (C)", f"{res['C']:.2f} dk")
            c2.metric("Üretim Kapasitesi", f"{res['reachable']:.2f} Adet")
            c3.metric("Hedef Uyumu", "✅ Evet" if res['reachable'] >= D - 0.01 else "❌ Hayır")

            tab1, tab2 = st.tabs(["İstasyon Detayları", "Operatör Verimliliği"])
            
            with tab1:
                station_data = []
                for j in J:
                    if res['ops_of_station'][j]:
                        station_data.append([f"İstasyon {j}", ", ".join(map(str, res['ops_of_station'][j]))])
                st.table(pd.DataFrame(station_data, columns=["İstasyon", "Atanan Operasyonlar"]))

            with tab2:
                worker_data = []
                for w in W:
                    if res['stations_of_worker'][w]:
                        worker_data.append([f"Operatör {w}", ", ".join(map(str, res['stations_of_worker'][w])), f"%{res['worker_U'][w]:.2f}"])
                st.table(pd.DataFrame(worker_data, columns=["Operatör", "Sorumlu Olduğu İstasyonlar", "Doluluk Oranı"]))
        else:
            st.error("Bu operatör sayısı için uygun bir çözüm bulunamadı.")
