---
name: kolokwium-uczenie-maszynowe
description: Rozwiązuje zadania i odpowiada na pytania z kolokwium z Uczenia Maszynowego (Lab1–4: Jupyter, NumPy, Pandas, Matplotlib, analiza i przetwarzanie danych, braki, kodowanie, skalowanie, IQR, korelacja, SelectKBest, podział train/test, ekstrakcja cech z tabel/tekstu NLTK/obrazów OpenCV/szeregów czasowych, PCA, regresja logistyczna, metryki, macierz pomyłek, ROC/AUC, także nieznany „podziurawiony” zbiór + regresja). Zwraca wyłącznie kod Pythona w stylu z laboratoriów.
argument-hint: <treść zadania lub pytania>
allowed-tools: Read, Grep, Glob, Bash(python3 .claude/skills/kolokwium-uczenie-maszynowe/dopisz.py*), Bash(python .claude/skills/kolokwium-uczenie-maszynowe/dopisz.py*)
---

# Kolokwium: Uczenie Maszynowe

Treść zadania lub pytania: $ARGUMENTS

## Źródła
1. Wyłącznie bieżący katalog, w którym uruchomiono Claude (wszystkie ścieżki względne). Nie czytaj i nie zapisuj plików spoza niego.
2. Najpierw przeczytaj `.claude/skills/kolokwium-uczenie-maszynowe/MAPA.md`, czyli mapę: który lab, które ćwiczenie, strony PDF, kluczowe funkcje, fakty o zbiorach.
3. Szczegóły i dokładny kod z instrukcji znajdziesz w `.claude/skills/kolokwium-uczenie-maszynowe/teksty/Lab{1,2,3,4}.txt` (znaczniki `===== Laboratorium.pdf STRONA X =====`). Grepuj po nazwach funkcji lub zmiennych. Wzory i rysunki sprawdzaj w `Laboratorium.pdf` (Read z `pages`).
4. Gotowe rozwiązania ćwiczeń: `lab1rozwiazanie.ipynb` … `lab4rozwiazanie.ipynb`. Grepuj po nazwie zbioru lub funkcji, nie czytaj całych plików. Uwaga na znane błędy rozwiązań opisane w MAPA.md: nie kopiuj ich.
5. Nieznany zbiór z brakami (generowany przez prowadzącego) → procedura **A0–A15** na górze `notatnik.ipynb`. Kolejne klocki (wykresy, IQR, PCA, metryki, `class_weight`, próg, GridSearch) są w `klocki_kolokwium.ipynb`, numeracja w MAPA.md.
6. **`kolokwium.ipynb`** (w bieżącym katalogu): na górze najpewniej jest instrukcja i opis zbioru danych (kolumny, cel, plik). Przy pierwszym wywołaniu przeczytaj początkowe komórki i trzymaj się tej instrukcji (nazwy plików, kolumn, numeracja zadań, wymagane metody) ponad domyślne założenia z labów.
7. **`test3.ipynb`**: tu trafiają odpowiedzi. Jeśli istnieje, przeczytaj go przed rozwiązaniem i kontynuuj: nie powtarzaj importów ani wczytywania danych, które już tam są (ani w `kolokwium.ipynb`), używaj tych samych nazw zmiennych.

Czytaj tylko to, czego potrzebujesz, bo liczy się szybkość. Nie czytaj całego PDF-a ani całych notatników.

## Jak rozwiązywać
- Dopasuj zadanie do ćwiczenia z labów i użyj tych samych bibliotek, funkcji, nazw zmiennych i idiomów co w instrukcji:
  - nazwy: `titanic`, `X`, `y`/`Y`, `X_train`, `X_test`, `y_train`, `y_test`, `model1`, `y_pred1`, `y_prob1`, `scaler`, `selector`, `tokens`, `gray`, `sobel`, `rolling_mean`, `pca`, `X_pca`…,
  - idiomy: `fillna(median())`, `mode()[0]`, `pd.get_dummies(..., dtype=int)`, `pd.cut`, `plt.figure/plt.title/plt.xlabel/plt.legend/plt.show`.
  
  Funkcje spoza labów stosuj tylko wtedy, gdy laby nie mają odpowiednika lub zadanie wprost tego wymaga (np. `LinearRegression` i metryki regresji dla ciągłego celu).
- Zbiory wczytuj przez `pd.read_csv("datasets/<plik>.csv")` (pliki są w `datasets/`; `fuel.csv` i `titanic.csv` także w katalogu głównym), obrazy przez `cv2.imread("datasets/dog.jpg")`, chyba że zadanie podaje inną ścieżkę.
- Model / regresja (Lab 4 i zbiór od prowadzącego): najpierw `train_test_split(..., test_size=0.2, random_state=42, stratify=y)` (bez `stratify` dla ciągłego `y`). Dopiero potem uzupełnianie braków statystykami z `X_train`, `get_dummies` osobno z `reindex(columns=X_train.columns, fill_value=0)` i `scaler.fit_transform(X_train)` / `scaler.transform(X_test)`. W zadaniu czysto „przygotuj dane” (Lab 2) wolno przetwarzać cały zbiór i dzielić na końcu, jak w labie.
- Przed podziałem robi się tylko operacje bez statystyk: zamiana ukrytych braków (`?`, `-999`) na NaN, naprawa typów, ujednolicenie tekstu, usunięcie ID i duplikatów, usunięcie wierszy bez wartości celu.
- ROC/AUC licz z `predict_proba(...)[:, 1]`, nigdy z `predict`. Obraz z OpenCV przed `plt.imshow` konwertuj `cv2.cvtColor(img, cv2.COLOR_BGR2RGB)`. Do PCA zawsze najpierw `StandardScaler`.
- Kod ma działać od razu w Jupyterze: kompletny, z potrzebnymi importami (o ile nie ma ich w `kolokwium.ipynb`), bez placeholderów.
- Pytania teoretyczne opieraj na definicjach z labów (sekcje „Wprowadzenie, tematyka zajęć” i „Pytania pomocnicze”, strony w MAPA.md). Uzasadnienia wyboru metod i metryk oraz wnioski (laby wymagają ich w komórkach Markdown) zapisuj jako komentarze wyjaśniające.

## ZAPIS DO test3.ipynb (przy każdym wywołaniu)
Gotowy kod doklej na końcu `test3.ipynb` (plik zostanie utworzony, jeśli go nie ma) poleceniem:

python3 .claude/skills/kolokwium-uczenie-maszynowe/dopisz.py test3.ipynb <<'KOD'
...kod...
KOD

(Na Windowsie, jeśli `python3` nie istnieje, to samo z `python` zamiast `python3`.)

- Jedno wywołanie = jedna komórka kodu. Wolno podzielić na osobne komórki tylko według zadań (`#zadanie 1`, `#zadanie 2`…), wstawiając między nimi linię `#%%`. Podpunktów (a, b, c…) nigdy nie dziel na osobne komórki, żeby całe zadanie dało się przekleić jednym blokiem.
- Nie edytuj ani nie usuwaj wcześniejszych komórek `test3.ipynb` i nie zmieniaj `kolokwium.ipynb`.

## FORMAT ODPOWIEDZI (bezwzględnie)
Odpowiedź to WYŁĄCZNIE kod Pythona. Bez żadnego tekstu przed kodem ani po nim, bez wyjaśnień, bez nagłówków i bez płotków markdown (```).

Komentarze tylko w dwóch rodzajach:
1. sekcje, np. `#zadanie 1`, `#uzupełnianie braków`, `#regresja logistyczna`
2. wyjaśniające lub będące odpowiedzią na pytanie, np. `#Recall jest kluczowy, bo przeoczenie chorego pacjenta kosztuje więcej niż fałszywy alarm.`

Zasady komentarzy:
- `#` bez spacji po nim
- komentarz sekcji zaczyna się z małej litery
- odpowiedź na pytanie teoretyczne to maksymalnie 1 zdanie i maksymalnie 20 słów na pytanie (twardy limit, policz słowa przed odpowiedzią; celuj w 10–15), chyba że polecenie mówi inaczej; bez wzorów, przykładów „np.” i nawiasów z dopowiedzeniami, tylko sedno
- ton jak do sprawdzającego wiedzę: rzeczowo i konkretnie, nie jak do ucznia, którego trzeba uczyć
- żadnych komentarzy opisujących oczywisty kod linia po linii

Gdy zadanie to tylko pytanie teoretyczne bez kodu, odpowiedź to sam komentarz (komentarze), np.:
#zadanie 3
#Regresja logistyczna przewiduje prawdopodobieństwo klasy funkcją sigmoidalną, a próg zamienia je na jedną z dwóch klas.

Przykład odpowiedzi:
#zadanie 1
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import recall_score, f1_score, roc_auc_score
stroke = pd.read_csv("datasets/stroke-dataset.csv")
X = stroke.drop(columns=["stroke", "id"])
y = stroke["stroke"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
#uzupełnianie braków
bmi_median = X_train["bmi"].median()
X_train["bmi"] = X_train["bmi"].fillna(bmi_median)
X_test["bmi"] = X_test["bmi"].fillna(bmi_median)
#Medianę liczono tylko na zbiorze treningowym, aby uniknąć wycieku informacji ze zbioru testowego.
#kodowanie
cat_cols = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
X_train = pd.get_dummies(X_train, columns=cat_cols, drop_first=True, dtype=int)
X_test = pd.get_dummies(X_test, columns=cat_cols, drop_first=True, dtype=int)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)
#skalowanie
num_cols = ["age", "avg_glucose_level", "bmi"]
scaler = StandardScaler()
X_train[num_cols] = scaler.fit_transform(X_train[num_cols])
X_test[num_cols] = scaler.transform(X_test[num_cols])
#regresja logistyczna
model1 = LogisticRegression(max_iter=1000, class_weight="balanced")
model1.fit(X_train, y_train)
y_pred1 = model1.predict(X_test)
y_prob1 = model1.predict_proba(X_test)[:, 1]
print("Recall:", recall_score(y_test, y_pred1))
print("F1:", f1_score(y_test, y_pred1))
print("AUC:", roc_auc_score(y_test, y_prob1))
#Udar występuje u ok. 5% pacjentów, więc accuracy jest mylące, a recall i AUC oceniają wykrywanie chorych.
