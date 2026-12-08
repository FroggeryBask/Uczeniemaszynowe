# Mapa materiałów: Uczenie Maszynowe (kolokwium, Lab 1–4)

## Pliki
Katalog główny repozytorium (zapasowo: `/home/gabriela/Downloads/kolos uczenie maszynowe 2/`).

| Plik | Zawartość |
|---|---|
| `Laboratorium.pdf` | instrukcje Lab 1–7. Kolokwium obejmuje **Lab 1: s. 1–11, Lab 2: s. 12–24, Lab 3: s. 25–42, Lab 4: s. 43–56** (od s. 57 jest Lab 5, poza zakresem) |
| `lab1rozwiazanie.ipynb` … `lab4rozwiazanie.ipynb` | gotowe rozwiązania (instrukcja + ćwiczenia samodzielne) |
| `lab3.ipynb`, `lab4.ipynb` | te same notatniki z niewypełnionymi ćwiczeniami samodzielnymi |
| `klocki_kolokwium.ipynb` | gotowe komórki z decyzjami „jeśli wynik X → krok Y”, sekcje 0–19 (indeks niżej) |
| `notatnik.ipynb` | **na górze procedura A0–A15: nieznany „podziurawiony” zbiór → ukryte braki → podział → imputacja → kodowanie → skalowanie → regresja liniowa/logistyczna**; niżej teoria (rozdziały 1–9) i gotowe zdania do Markdown |
| `datasets/` (`Datasets` → dowiązanie) | wszystkie zbiory; `fuel.csv` i `titanic.csv` także w katalogu głównym |
| `kolokwium.ipynb` (jeśli istnieje) | notatnik roboczy na kolokwium; jeśli coś zawiera, to są już zrobione rzeczy |
| `oryginaly/` | oryginalne pliki przed porządkowaniem; nie używać |

Tekst z PDF do szybkiego Grepa: `.claude/skills/kolokwium-uczenie-maszynowe/teksty/Lab{1,2,3,4}.txt`, znaczniki `===== Laboratorium.pdf STRONA X =====`. Tekst jest kompletny (bez brakujących liter). Wzory (sigmoid, metryki) i rysunki najlepiej czytać w PDF.

Biblioteki: numpy, pandas, matplotlib, scikit-learn, nltk, opencv-python (`cv2`), statsmodels. Instalacja w notatniku: `!{sys.executable} -m pip install nltk` (styl labów) lub `%pip install ...`.

---

## Fakty o zbiorach (`datasets/`)

| Plik | Wymiar | Braki | Uwagi |
|---|---|---|---|
| `titanic.csv` | 891×12 | Age 177, **Cabin 687 (77%)**, Embarked 2 | cel `Survived` 62/38; ID: PassengerId, Name, Ticket; Fare: Q3 = 31, max = 512 (outliery) |
| `fuel.csv` | 1067×13 | brak | ENGINESIZE, CYLINDERS, FUELCONSUMPTION_CITY/HWY/COMB, CO2EMISSIONS (Lab 1 samodz.) |
| `stroke-dataset.csv` | 5110×12 | bmi 201 | cel `stroke` **95/5 (niezbalansowany)**; id; kategorie: gender (Male/Female/**Other**), ever_married, work_type, Residence_type, smoking_status |
| `water-potability.csv` | 3276×10 | ph 491, Sulfate 781, Trihalomethanes 162 | cel `Potability` 61/39; wszystko liczbowe; słabe korelacje → słaby model (AUC ≈ 0.5–0.6) |
| `twitter-data.csv` | 162980×2 | clean_text 4, category 7 | tekst w `clean_text` (columns[0]) |
| `reddit-data.csv` | 37249×2 | clean_comment 100 | tekst w `clean_comment` |
| `dog.jpg`, `horses.jpg` | – | – | `cv2.imread("datasets/dog.jpg")` |
| `milk.csv` | 168×2 | brak | `Date`, `Production` (miesięczne, sezonowość 12) |
| `airline-passengers.csv` | 144×2 | brak | `Month`, `Passengers` (sezonowość rośnie z trendem → multiplicative) |
| `iris.csv` | 150×6 | brak | **`Id` na początku** → `X = iris.iloc[:,1:5]`; `Species`; PCA 2 skł. ≈ 95,8% |
| `wine.csv` | 1143×13 | brak | 11 cech, `quality`, **`Id` na końcu** → `X = wine.iloc[:,0:11]`; PCA 2 skł. ≈ 43% |
| `breast-cancer.csv` | 569×32 | brak | `id`, cel `diagnosis` M/B → `map({'B':0,'M':1})` 63/37 |
| `bank-customers.csv` | 10000×14 | brak | usunąć RowNumber, CustomerId, Surname; kategorie Geography, Gender; cel `Exited` 80/20 |

---

## LAB 1: Przygotowanie środowiska (s. 1–11)
`import numpy as np; import pandas as pd; import matplotlib.pyplot as plt`

**Teoria (s. 3):** Jupyter Notebook (komórki Code i Markdown, kernel), NumPy (tablice wielowymiarowe, operacje numeryczne, indeksowanie, liczby losowe), Pandas (dane tabelaryczne), Matplotlib (wykresy liniowe, punktowe, histogramy).

| Ćw. | Strony | Temat | Kluczowy kod |
|---|---|---|---|
| 1 | 4 | Jupyter | komórki Code/Markdown, `print("Hello World!")` |
| 2 | 5–6 | NumPy | `np.arange(1, 21)`, `ndim`, `shape`, `size`, `tablica[10]`, `np.sum/mean/max/min`, `tablica[-2:]`, `tablica[::2]`, 2D `tablica2D[1]`, `tablica2D[:, 2]`, `np.random.randint(0, 101, 20)`, `np.sort(...)` i `[::-1]` |
| 3 | 6–7 | Pandas, titanic | `pd.read_csv("titanic.csv")`, `head()`, `shape`, `columns`, `describe()`, `isnull().any()`, `isnull().sum()` |
| 4 | 7–8 | wykresy | `plt.plot(titanic["Fare"].head(15), marker='o')`, `plt.scatter(Age, Fare)`, `plt.hist(Age.dropna(), bins=15)`, tytuł, osie, `legend()`, `plt.savefig("...png")` przed `plt.show()` |

**Samodzielne (s. 9–10):**
1. NumPy: `np.arange(10, 51)`, ndim/shape/size, suma/średnia/max/min/mediana/std, 20 ostatnich elementów, nieparzyste indeksy `[1::2]`, 50 losowych 1–100, sortowanie rosnąco/malejąco, mediana i std, wnioski.
2. `fuel.csv`: wczytanie, head, liczba wierszy/kolumn, nazwy kolumn, describe, braki; wykres liniowy łącznego zużycia dla 20 pierwszych aut (`FUELCONSUMPTION_COMB`), punktowy ENGINESIZE vs CO2EMISSIONS, histogram CO2EMISSIONS; tytuł, osie, legenda, PNG, opis wniosków.

**Pytania pomocnicze (s. 10):** tworzenie i uruchamianie notatnika; NumPy vs Pandas vs Matplotlib; tablica NumPy vs lista (jeden typ, operacje wektorowe, szybkość); shape/size/ndim; co to DataFrame; typy wykresów Matplotlib.

---

## LAB 2: Przygotowanie danych (s. 12–24)
`from sklearn.preprocessing import LabelEncoder, MinMaxScaler, StandardScaler; from sklearn.feature_selection import SelectKBest, f_classif; from sklearn.model_selection import train_test_split`

**Teoria (s. 14–18):**
- etapy projektu ML (s. 14, 9 kroków: problem, zebranie danych, analiza, przetwarzanie, wybór i trening modelu, testowanie, optymalizacja, prezentacja, wdrożenie);
- analiza jakości danych (s. 15);
- metody uzupełniania braków (s. 15: średnia przy rozkładzie normalnym bez outlierów, mediana przy skośnym lub z outlierami, moda dla kategorycznych, usunięcie);
- kodowanie kategorycznych: Label vs One-Hot (s. 15–16);
- skalowanie: Min-Max vs standaryzacja Z-score (s. 16);
- wartości odstające: boxplot, IQR (s. 17);
- selekcja cech: korelacja, SelectKBest (s. 17);
- podział train/test (s. 18);
- **overfitting / underfitting** i sposoby przeciwdziałania (s. 18).

| Ćw. | Strony | Temat | Kluczowy kod |
|---|---|---|---|
| 1 | 19–22 | pełne przygotowanie titanic | `isnull().sum()`, `titanic["Age"].fillna(titanic["Age"].median())`, `Embarked.fillna(mode()[0])`, `drop(columns=["Cabin"])`, `LabelEncoder().fit_transform(titanic["Sex"])`, `pd.get_dummies(columns=["Embarked"], dtype=int)`, `MinMaxScaler` i `StandardScaler` na Age/Fare (na `copy()`), histogramy porównawcze, `plt.boxplot(Fare)`, IQR `quantile(0.25/0.75)`, `1.5*iqr`, `plt.axvline` granic, `select_dtypes(include=[np.number]).corr()`, `plt.imshow(correlation, cmap='coolwarm')`, X/Y, `SelectKBest(score_func=f_classif, k=5)`, `get_support()`, `train_test_split(X, Y, test_size=0.2, random_state=42, stratify=Y)` |

W Lab 2 całe przetwarzanie robione jest na całym zbiorze, a podział na końcu (bez modelu). Przy modelu obowiązuje kolejność z Lab 4 (najpierw podział).

**Samodzielne (s. 23):** 1) `stroke-dataset.csv`, 2) `water-potability.csv`. Pełna analiza i przetwarzanie, każdy etap z uzasadnieniem i wnioskami w Markdown, podsumowanie na końcu. Rozwiązania: `lab2rozwiazanie.ipynb` (stroke: bmi mediana, get_dummies 5 kolumn, usunięcie id, MinMax age/avg_glucose_level/bmi, SelectKBest k=10; water: mediana ph/Sulfate/Trihalomethanes, MinMax wszystkich cech, SelectKBest k=5).

**Pytania pomocnicze (s. 23):** dlaczego analiza i przetwarzanie danych są kluczowe w ML; co składa się na analizę danych; co składa się na przetwarzanie danych; Label Encoding vs One-Hot Encoding.

---

## LAB 3: Ekstrakcja cech z danych (s. 25–42)
`import nltk; from nltk.tokenize import word_tokenize; from nltk.stem import PorterStemmer, WordNetLemmatizer; from nltk.corpus import stopwords; import cv2; from statsmodels.tsa.seasonal import seasonal_decompose; from sklearn.decomposition import PCA`

**Teoria (s. 27–29):**
- ekstrakcja cech z tabel (s. 27: BMI z wagi i wzrostu, wiek z daty urodzenia, grupy wiekowe, kraj → kontynent, dochód na członka rodziny);
- tekst (s. 27–28: tokenizacja, stemming, lematyzacja, usuwanie stop words);
- obraz (s. 28: histogram kolorów, wykrywanie krawędzi Sobel/Prewitt/Roberts);
- szereg czasowy (s. 29): statystyki (średnia, wariancja, skośność i kurtoza, kwantyle), średnia i std kroczące, transformata Fouriera, dekompozycja na trend, sezonowość i reszty;
- PCA (s. 29).

| Ćw. | Strony | Temat | Kluczowy kod |
|---|---|---|---|
| 1 | 30–31 | tabela, titanic | `pd.cut(titanic["Age"], bins=[0,18,35,60,100], labels=["Dziecko","Młody","Dorosły","Senior"])`, `value_counts()`, `FamilySize = SibSp + Parch + 1` |
| 2 | 31–32 | tekst, `twitter-data.csv` | `nltk.download('punkt'/'punkt_tab'/'stopwords'/'wordnet')`, `dropna()`, `text_column = twitter_clean.columns[0]`, `tokens = ...apply(word_tokenize)`, `PorterStemmer().stem`, `WordNetLemmatizer().lemmatize`, `set(stopwords.words('english'))`, `word.lower() not in stop_words` |
| 3 | 32–34 | obraz, `dog.jpg` | `cv2.imread`, `cv2.cvtColor(..., cv2.COLOR_BGR2GRAY)`, `plt.hist(gray.ravel(), bins=256)`, `cv2.Sobel(gray, cv2.CV_64F, 1, 0)` + `cv2.magnitude`, Prewitt/Roberts przez `np.array` maski + `cv2.filter2D(gray, -1, kernel)` + `cv2.add`, siatka `plt.subplot(2,2,i+1)` |
| 4 | 34–36 | szereg, `milk.csv` | `mean/max/min/var/std/median`, `quantile([0.25,0.5,0.75])`, `rolling(window=12).mean()`, `rolling(window=12).std()`, `np.fft.fft`, `np.fft.fftfreq`, `seasonal_decompose(milk["Production"], model='additive', period=12)` → trend/seasonal/resid, `plt.subplot(4,1,i)` |
| 5 | 36–37 | PCA, `iris.csv` | `X = iris.iloc[:,1:5]`, `StandardScaler().fit_transform(X)`, `PCA(n_components=2)`, `fit_transform`, `explained_variance_ratio_`, scatter PC1/PC2 (kolor wg `Species`) |

**Samodzielne (s. 38–41):**
1. stroke: `AgeGroup` (`Child` 0–17, `YoungAdult` 18–30, `Adult` 31–64, `Senior` 65+) i `BMICategory` (`Underweight` < 18,5, `NormalWeight` 18,5–25, `Overweight` 25–30, `Obese` 30+), liczebności, wykresy słupkowe.
2. `reddit-data.csv`: jak Ćw. 2 + lematyzacja.
3. `horses.jpg`: jak Ćw. 3.
4. `airline-passengers.csv`: jak Ćw. 4 (okna 3/6/12; dekompozycja additive i multiplicative).
5. `wine.csv`: jak Ćw. 5 (`X = wine.iloc[:,0:11]`), dodatkowo „macierz składowych głównych” (`pca.components_`) i interpretacja % wariancji.

**Pytania pomocnicze (s. 41):** co to ekstrakcja cech i dlaczego jest kluczowa; ekstrakcja z danych tabelarycznych; tekstowych; obrazów; szeregów czasowych; co to i jak wykonać redukcję wymiarowości.

---

## LAB 4: Budowanie modeli klasyfikacji (s. 43–56)
`from sklearn.linear_model import LogisticRegression; from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_curve, roc_auc_score, confusion_matrix, ConfusionMatrixDisplay`

**Teoria (s. 45–50):**
- rodzaje uczenia (s. 45–46): nadzorowane, nienadzorowane, pół-nadzorowane, przez wzmacnianie;
- klasyfikacja binarna;
- regresja logistyczna (s. 46–47): wzór P(Y=1) = 1/(1+e^-(β0+β1x1+…)), funkcja sigmoidalna, próg 0,5;
- macierz pomyłek (s. 48): TP, FP, FN, TN;
- metryki (s. 48–50): accuracy, precision, recall (TPR), F1, FPR, classification report, krzywa ROC, AUC (1 = idealnie, 0,5 = losowo).

| Ćw. | Strony | Temat | Kluczowy kod |
|---|---|---|---|
| 1 | 51–54 | titanic, 2 modele | Model 1: `model1 = LogisticRegression(max_iter=1000)`, `fit(X_train1, y_train1)`, `y_pred1 = predict`, `y_prob1 = predict_proba(X_test1)[:, 1]`, `acc1/pre1/rec1/f11`, `roc_auc_score(y_test1, y_prob1)`, `roc_curve(y_test1, y_prob1)`, wykres ROC z przekątną `'r--'`, `ConfusionMatrixDisplay(confusion_matrix(...)).plot(cmap="Blues")`. Model 2: zbiór z `AgeGroup`, `FamilySize` → `X_train2…`, `model2`, te same metryki; krok 12 – porównanie modeli |

**Samodzielne (s. 54–55):** regresja logistyczna, wybór parametrów, metryki z uzasadnieniem wyboru, Markdown z wnioskami:
1. stroke: 2 modele (bez i z `AgeGroup` + `BMICategory`), porównanie;
2. water-potability;
3. breast-cancer: analiza, przetwarzanie, „czy można wyodrębnić nowe cechy?” z uzasadnieniem;
4. bank-customers: jak w 3.

Rozwiązania w `lab4rozwiazanie.ipynb`:
- stroke: `class_weight='balanced'`, pętla progów 0.5–0.1;
- water: RFE (5 cech), GridSearchCV (C, class_weight, StratifiedKFold(5), scoring='roc_auc');
- cancer i bank: `classification_report`.

**Pytania pomocnicze (s. 56):** główne rodzaje uczenia maszynowego; co to klasyfikacja binarna; dlaczego regresja logistyczna jest algorytmem klasyfikacji binarnej; jak działa regresja logistyczna; jak oceniać modele klasyfikacji binarnej; czym jest i co przedstawia macierz pomyłek.

---

## Znane błędy w `lab*rozwiazanie.ipynb` (nie kopiować)
- Lab 1: sortowanie „malejąco” `[::1]` i „rosnąco” `[::-1]` zamienione.
- Lab 3:
  - `plt.imshow(dog)` bez konwersji BGR→RGB,
  - wykres „odchylenia kroczącego” airline rysuje średnie kroczące,
  - porównanie operatorów dla koni używa `gray` z psa,
  - dekompozycja airline rysuje jako oryginał `milk["Production"]`.
- Lab 4:
  - ROC/AUC liczone z `y_pred` zamiast `y_prob` (PDF robi to poprawnie, z `y_prob1`),
  - w cancer `scaler.fit_transform` zamiast nowo utworzonego `standardc`,
  - `print("X:", X.shape)` drukuje stary X.

---

## Indeks klocków (`klocki_kolokwium.ipynb`) i procedury A (`notatnik.ipynb`)
| Temat | Klocek |
|---|---|
| NumPy | 1.1–1.6 |
| ścieżki plików, wczytanie, info, describe, typy kolumn, braki, rozkład klas | 2.1–2.7 |
| wykresy liniowy/punktowy/histogram/słupkowy | 3.1–3.4 |
| braki: tabela %, usunięcie kolumny, mediana, średnia, moda, dropna | 4.1–4.7 |
| usunięcie ID | 5 |
| kodowanie map / LabelEncoder / get_dummies / cel M-B | 6.1–6.5 |
| MinMax / Z-score / porównanie | 7.1–7.3 |
| boxplot, IQR, histogram z granicami, usuwanie | 8.1–8.4 |
| korelacja, heatmapa, SelectKBest, podział 8:2 | 9.1–9.6 |
| pd.cut, FamilySize, cechy tabelaryczne | 10 |
| NLTK: tokenizacja, stemming, lematyzacja, stop words, BoW | 11 |
| OpenCV: histogram, Sobel, Prewitt, Roberts | 12 |
| szereg: statystyki, rolling, FFT, dekompozycja | 13 |
| PCA, wariancja, ładunki | 14 |
| przygotowanie do modelu bez wycieku | 15.1–15.7 |
| regresja logistyczna | 16 |
| metryki, raport, macierz pomyłek, ROC, porównanie | 17.1–17.5 |
| class_weight, próg, współczynniki, RFE, GridSearchCV, model 2 | 18.1–18.6 |
| ściąga błędów | 19 |
| **nieznany zbiór z dziurami**: ukryte braki (`?`, `-999`), typy, ID/duplikaty, raport braków, TARGET i typ zadania, podział, imputacja z train, kodowanie, skalowanie | `notatnik.ipynb` A0–A12 |
| regresja liniowa (MAE, MSE, RMSE, R², baseline, współczynniki, reszty, Ridge/Lasso) | `notatnik.ipynb` A13–A13c |
| regresja logistyczna na nieznanym zbiorze | `notatnik.ipynb` A14 |

## Szybki indeks: gdzie co jest w PDF
- Jupyter, NumPy, Pandas, Matplotlib (teoria) → s. 3
- NumPy ćwiczenia → s. 5–6, 9
- read_csv/head/describe/isnull → s. 6–7
- wykresy + savefig → s. 7–8, 10
- etapy projektu ML → s. 14
- braki i metody uzupełniania → s. 15, 19–20
- Label vs One-Hot → s. 15–16, 20
- MinMax / StandardScaler → s. 16, 20
- outliery, IQR, boxplot → s. 17, 21
- korelacja, SelectKBest → s. 17, 21–22
- train_test_split, stratify → s. 18, 22
- overfitting / underfitting → s. 18
- ekstrakcja cech: tabela → s. 27, 30
- tekst NLTK → s. 27–28, 31–32
- obraz OpenCV, krawędzie → s. 28, 32–34
- szereg czasowy, FFT, dekompozycja → s. 29, 34–36
- PCA → s. 29, 36–37
- rodzaje uczenia → s. 45–46
- regresja logistyczna, sigmoid → s. 46–47
- macierz pomyłek → s. 48
- metryki, ROC, AUC → s. 48–50
- model 1 i 2 titanic → s. 51–54
