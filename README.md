# Student Lifestyle + Depression Risk Analysis

학생의 생활 패턴 데이터를 기반으로 우울증 위험 확률과 생활 유형을 함께 보여주는
Streamlit 데이터 분석 프로젝트입니다.

![우울증 위험 분석 데모](docs-demo.jpg)

## 담당 역할

- 데이터 분포와 변수 관계 시각화
- 생활 패턴 기반 학생 유형 해석
- Random Forest 기반 우울증 위험 예측 흐름 구성
- Streamlit 데모 화면 구성과 결과 해석 정리

## 시스템 아키텍처

```mermaid
flowchart TB
    A["student_lifestyle_100k.csv"] --> B["EDA / Visualization"]
    A --> C["Feature Preprocessing"]
    C --> C1["Numeric Scaling"]
    C --> C2["Gender One-Hot Encoding"]
    C --> C3["Department One-Hot Encoding"]
    C1 --> D["KMeans Student Type"]
    C2 --> D
    C1 --> E["Random Forest Depression Risk"]
    C2 --> E
    C3 --> E
    D --> F["Streamlit Dashboard"]
    E --> F
    F --> G["Student Type + Risk Probability"]
```

## 처리 흐름

1. 사용자가 성별, 전공, 나이, CGPA, 수면, 공부 시간, SNS 사용량, 활동량, 스트레스 값을 입력합니다.
2. 수치형 변수는 `StandardScaler`로 정규화합니다.
3. 성별과 전공은 One-Hot Encoding으로 변환합니다.
4. KMeans 모델은 생활 패턴을 학생 유형으로 분류합니다.
5. Random Forest 모델은 우울증 위험 확률을 예측합니다.
6. Streamlit 화면에서 학생 유형과 위험도를 함께 표시합니다.

## 주요 기술

- Python
- Pandas / NumPy
- Scikit-learn
- Streamlit

## 실행 방법

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

## 프로젝트 구조

```text
.
|-- app.py                          # Streamlit demo application
|-- data/student_lifestyle_100k.csv # 분석 및 예측 입력 데이터
|-- models/student_model.pkl        # KMeans / scaler bundle
|-- models/rf.pickle.gz             # 압축 Random Forest 모델
|-- src/train_random_forest.py      # 원본 학습 실험 코드
|-- src/inspect_cluster_model.py
|-- docs-demo.jpg
|-- requirements.txt
`-- README.md
```

## 모델 파일 정리

원본 `rf.pickle`은 약 160MB로 GitHub 일반 파일 제한을 초과합니다. 따라서 저장소에는
동일 모델을 gzip으로 압축한 `models/rf.pickle.gz`를 포함했고, `app.py`에서 압축을
해제하며 로드하도록 구성했습니다.

## 트러블슈팅

| 문제 | 원인 | 해결 |
|---|---|---|
| GitHub에 `rf.pickle`을 올릴 수 없음 | 원본 모델 파일이 약 160MB로 GitHub 일반 파일 제한을 초과함 | `rf.pickle.gz`로 압축해 약 32MB로 줄이고 `gzip.open()`으로 로드 |
| Streamlit 실행 시 모델을 찾지 못함 | 실행 위치가 달라 상대 경로가 깨짐 | `Path(__file__).resolve().parent` 기준으로 `data`, `models` 경로를 고정 |
| Random Forest 입력 차원이 맞지 않음 | 학습 시 사용한 numeric, gender, department 인코딩 순서와 앱 입력 순서가 다름 | `num_cols`, `bin_cols`, `cat_cols`를 명시하고 같은 순서로 `StandardScaler`와 One-Hot Encoding 적용 |
| 신규 전공 카테고리에서 인코딩 오류 가능성 | 학습 데이터에 없는 Department 값은 OneHotEncoder가 처리하지 못함 | 현재 앱은 데이터셋에 존재하는 전공만 selectbox로 노출해 미등록 카테고리 입력을 차단 |
| 모델 성능 해석이 단순 정확도에 치우침 | 우울증 클래스 비율이 불균형해 accuracy만으로 성능을 설명하기 어려움 | confusion matrix, precision, recall, F1-score를 함께 확인하도록 학습 실험 코드를 분리 |

## 향후 계획

- `rf.pickle.gz` 대신 재현 가능한 학습 스크립트와 경량 모델만 유지
- class imbalance에 대한 threshold 조정과 calibration 추가
- 입력값 변화에 따른 위험도 민감도 시각화
- Streamlit 화면에 모델 설명과 주요 변수 영향도를 추가
