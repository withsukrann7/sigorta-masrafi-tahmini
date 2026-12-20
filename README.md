# Sigorta masrafı tahmini (Streamlit)

Yapay zeka dersi projesi. Kaggle insurance veri setiyle eğitilmiş lineer regresyon modeli, yıllık sağlık sigortası masrafını tahmin eder.

- `app.py`: Streamlit arayüzü
- `model.joblib`: Kaggle'da eğitilip kaydedilen model, scaler, sütunlar ve metrikler
- `insurance.csv`: veri seti (1338 satır)

Yerelde çalıştırmak için:

```bash
pip install -r requirements.txt
streamlit run app.py
```
