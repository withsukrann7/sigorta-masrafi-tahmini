"""Sigorta masrafı tahmin arayüzü. Çalıştırmak için: streamlit run app.py"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Sigorta masrafı tahmini", page_icon="💊", layout="centered")


@st.cache_resource
def load():
    return joblib.load("model.joblib")


b = load()
model, scaler, columns, num_cols, metrics = b["model"], b["scaler"], b["columns"], b["num_cols"], b["metrics"]

st.title("Yıllık sigorta masrafı tahmini")
st.write(
    "Bilgilerini gir, doğrusal regresyon modeli yıllık sağlık sigortası masrafını tahmin etsin. "
    "Veri seti ABD'ye ait olduğu için tutarlar dolar cinsindendir."
)

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Yaş", 18, 64, 30)
    sex = st.radio("Cinsiyet", ["Erkek", "Kadın"], horizontal=True)
    children = st.slider("Çocuk sayısı", 0, 5, 0)
with col2:
    bmi = st.slider("BMI (vücut kitle indeksi)", 16.0, 53.0, 28.0, step=0.1)
    with st.expander("BMI'mi bilmiyorum"):
        h = st.number_input("Boy (cm)", 120, 220, 170)
        w = st.number_input("Kilo (kg)", 30, 200, 70)
        st.write(f"Hesaplanan BMI: **{w / (h / 100) ** 2:.1f}** (yukarıdaki kaydırıcıya girebilirsin)")
    smoker = st.radio("Sigara içiyor mu?", ["Hayır", "Evet"], horizontal=True)
    region = st.selectbox("Bölge (ABD)", ["Kuzeydoğu", "Kuzeybatı", "Güneydoğu", "Güneybatı"])

REG = {"Kuzeydoğu": None, "Kuzeybatı": "region_northwest", "Güneydoğu": "region_southeast", "Güneybatı": "region_southwest"}


def make_row(smoker_val):
    """Girdileri notebook'taki ile aynı sütunlara ve aynı ölçeğe çevirir."""
    row = {c: 0 for c in columns}
    row.update(age=age, sex=1 if sex == "Kadın" else 0, bmi=bmi, children=children, smoker=smoker_val)
    if REG[region]:
        row[REG[region]] = 1
    df = pd.DataFrame([row], columns=columns).astype(float)
    df[num_cols] = scaler.transform(df[num_cols])
    return df


sm = 1 if smoker == "Evet" else 0
x = make_row(sm)
pred = float(model.predict(x)[0])
fmt = lambda v: f"{v:,.0f} $".replace(",", ".")
# Markdown metinlerinde (caption, write) $ işareti LaTeX sanılmasın diye kaçışlı sürüm
fmt_md = lambda v: fmt(v).replace("$", "\\$")

st.divider()
st.metric("Tahmini yıllık masraf", fmt(pred))
if pred < 0:
    st.warning(
        "Model bu değerler için sıfırın altında bir sonuç üretti. "
        "Doğrusal regresyonun alt sınırı yoktur; bu modelin bir sınırlılığıdır."
    )
else:
    mae = metrics["mae"]
    st.caption(f"Ortalama hata ±{fmt_md(mae)}: gerçek değer çoğunlukla {fmt_md(max(0, pred - mae))} ile {fmt_md(pred + mae)} arasında.")

# Her özelliğin katkısı = katsayı × (ölçeklenmiş) değer
st.subheader("Hangi özellik ne kadar etkiledi?")
contrib = pd.Series(model.coef_ * x.iloc[0].values, index=columns)
names = {"age": "Yaş", "sex": "Cinsiyet", "bmi": "BMI", "children": "Çocuk sayısı", "smoker": "Sigara"}
shown = {names[c]: contrib[c] for c in names}
shown["Bölge"] = contrib[[c for c in columns if c.startswith("region_")]].sum()
st.bar_chart(pd.Series(shown, name="Katkı (dolar)"), horizontal=True)
st.caption(
    f"Başlangıç noktası (intercept) {fmt_md(model.intercept_)}: eğitim setindeki ortalama yaş, BMI ve çocuk sayısına sahip, "
    "sigara içmeyen, kuzeydoğulu bir erkek. Çubuklar bunun üstüne eklenen ya da çıkarılan tutarlardır."
)

st.subheader("Sigara içse ve içmese")
c1, c2, c3 = st.columns(3)
p0, p1 = float(model.predict(make_row(0))[0]), float(model.predict(make_row(1))[0])
c1.metric("İçmiyorsa", fmt(p0))
c2.metric("İçiyorsa", fmt(p1))
c3.metric("Fark", "+" + fmt(p1 - p0))

with st.expander("Model performansı (test seti)"):
    m1, m2, m3 = st.columns(3)
    m1.metric("R²", f"{metrics['r2']:.2f}")
    m2.metric("MAE", fmt(metrics["mae"]))
    m3.metric("RMSE", fmt(metrics["rmse"]))

st.caption("Bu bir ders projesi tahminidir, gerçek bir sigorta teklifi değildir.")
