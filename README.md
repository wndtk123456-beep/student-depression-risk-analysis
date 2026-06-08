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
