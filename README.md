# Furiosa AI Agent - 학습 진행 현황

AI 개발자 양성 과정 학습 기록입니다. 각 Day를 클릭하면 그날의 상세 학습 내용(핵심 개념, 학습 파일, 코드 예제)으로 이동합니다.

학습 내용 · 핵심 키워드 칸에서 줄을 바꿔 `/ (퓨리오사 NPU)` 로 시작하는 부분은 Furiosa AI RNGD NPU 를 사용하며 공부 · 실습한 내용입니다 (Day41 ~). 그 위는 기존 수업 내용이고, 하루 전체가 NPU 실습인 날은 `(퓨리오사 NPU)` 로 바로 시작합니다.

---

## 📚 학습 일지

| Day | 학습 내용 | 날짜 | 핵심 키워드 |
|:---:|---------|:---:|-----------|
| **[Day01](docs/Day01.md)** | Keras 기초 | 2026-08-31 | Sequential, Dense, Batch Processing, Deep Learning |
| **[Day02](docs/Day02.md)** | 다중 입력/출력 | 2026-09-01 | Matrix, Transpose, Multi-Input/Output, Train/Test 분할 |
| **[Day03](docs/Day03.md)** | 데이터 분할 고급 & 실제 데이터셋 | 2026-09-02 | train_test_split, Matplotlib 시각화, 공개 데이터셋 활용 |
| **[Day04](docs/Day04.md)** | 회귀 모델 평가 메트릭 & EDA | 2026-09-03 | R2 Score, RMSE, MSE, Pandas EDA, 결측치 분석 |
| **[Day05](docs/Day05.md)** | Kaggle 실제 데이터셋 & 제출 | 2026-09-04 | 대규모 데이터 처리, 결측치 처리 방법, 하이퍼파라미터 튜닝 |
| **[Day06](docs/Day06.md)** | Validation & 과적합 시각화 | 2026-09-07 | verbose, validation_data/split, History 시각화, EarlyStopping |
| **[Day07](docs/Day07.md)** | EarlyStopping 확대 & 이진 분류 | 2026-09-08 | patience/restore_best_weights, sigmoid, binary_crossentropy, metrics, stratify |
| **[Day08](docs/Day08.md)** | 다중 분류 & One-Hot Encoding | 2026-09-09 | softmax, categorical_crossentropy, to_categorical, OneHotEncoder, np.argmax |
| **[Day09](docs/Day09.md)** | 데이터 스케일링 & 모델 구조 확인 | 2026-09-10 | MinMaxScaler, fit/transform, 데이터 누수, model.summary, input_shape |
| **[Day10](docs/Day10.md)** | 스케일러 4종 비교 & 모델 저장/불러오기 | 2026-09-11 | StandardScaler, MaxAbsScaler, RobustScaler, model.save, load_model |
| **[Day11](docs/Day11.md)** | 가중치 저장 & ModelCheckpoint & Dropout & 함수형 모델 | 2026-09-14 | save_weights/load_weights, ModelCheckpoint, save_best_only, Dropout, Input/Model, 시드 고정 |
| **[Day12](docs/Day12.md)** | CPU/GPU 속도 비교 & CNN 입문 | 2026-09-15 | list_physical_devices, 소요 시간 비교, Conv2D, mnist, 이미지 스케일링 |
| **[Day13](docs/Day13.md)** | CNN 이미지 분류 실습 & padding · strides · MaxPooling | 2026-09-16 | Flatten, 4차원 reshape, fashion_mnist, cifar10/100, padding, strides, MaxPooling2D, val_acc |
| **[Day14](docs/Day14.md)** | MaxPooling · GAP 적용 & DNN vs CNN & 정형 데이터 Conv2D | 2026-09-17 | MaxPooling2D, GlobalAveragePooling2D, DNN reshape, BatchNormalization, 정형 데이터 4차원 reshape, (2,1) 커널 |
| **[Day15](docs/Day15.md)** | 함수형 전환 & ImageDataGenerator & npy 저장/불러오기 | 2026-09-18 | Input/Model, flow_from_directory, DirectoryIterator, sigmoid, batch_size/OOM, ModelCheckpoint, np.save/np.load |
| **[Day16](docs/Day16.md)** | 내 폴더 이미지 분류 & npy 저장/훈련/예측 분리 & 이미지 증폭 | 2026-09-21 | class_mode categorical, class_indices, train_test_split/stratify, load_img/img_to_array, np.expand_dims, model.save/load_model, datagen.flow |
| **[Day17](docs/Day17.md)** | 이미지 증폭으로 훈련 데이터 늘리기 & 클래스 불균형 맞추기 | 2026-09-22 | np.tile, flow(x, y) 튜플, randint/choice(replace=False), np.concatenate, 증폭 후 스케일링, np.where, validation_split vs validation_data |
| **[Day18](docs/Day18.md)** | learning_rate 직접 지정 & ReduceLROnPlateau & RNN · LSTM 입문 | 2026-09-23 | Adam(learning_rate), ReduceLROnPlateau, factor/patience, es vs rlr, SimpleRNN, (N, timesteps, features), input_length/input_dim, LSTM 파라미터 4배 |
| **[Day19](docs/Day19.md)** | GRU 파라미터 & split 함수로 시계열 자르기 & 범위 밖 예측 개선 | 2026-09-28 | GRU 파라미터 390, split_x, bbb[:, :-1] / bbb[:, -1], (6, 5, 2) 3차원 슬라이싱, input_shape=(4, 2), 스케일링, activation='linear', 수정 전/후 비교 |
| **[Day20](docs/Day20.md)** | split 함수로 여러 값 예측 & return_sequences · Flatten & Jena 기후 시계열 예측 | 2026-09-29 | split_x(size-1) 예측 데이터, reshape(-1, 2) → (N, 5, 2), Dense(2), return_sequences, ndim 에러, RNN + Flatten, Kaggle Jena Climate, 144칸 어긋난 x/y, 2차원 스케일링, float32 npy, Dense(144), RMSE |
| **[Day21](docs/Day21.md)** | Bidirectional RNN & Jena 기온 예측 비교 & LangChain 입문 | 2026-09-30 | Bidirectional, units × 2, 파라미터 × 2, model.add 누락, Bi-LSTM, LSTM vs Bidirectional, ChatOpenAI, invoke, API 키 관리, os.environ, .env / load_dotenv, base_url, PromptTemplate, LCEL, StrOutputParser |
| **[Day22](docs/Day22.md)** | Tokenizer와 One-Hot & 텍스트 감정 분류 (DNN · LSTM · One-Hot LSTM) & Embedding 층 & OpenAI 임베딩 | 2026-10-01 | Tokenizer, fit_on_texts, word_index, texts_to_sequences, pad_sequences, Embedding, OpenAIEmbeddings, embed_query, dimensions |
| **[Day23](docs/Day23.md)** | Reuters · IMDB 텍스트 분류 & sparse_categorical_crossentropy & 표 데이터 LSTM & Reshape 층 | 2026-10-02 | reuters, imdb, num_words, test_split, sparse_categorical_crossentropy, Reshape, target_shape |
| **[Day24](docs/Day24.md)** | Jena 기온 예측 Conv2D · Conv1D & Conv1D padding='same' & Chroma 벡터 DB 저장 · 검색 · Retriever | 2026-10-06 | Conv1D, TextLoader, RecursiveCharacterTextSplitter, chunk_size, chunk_overlap, load_and_split, split_documents, glob, Chroma, from_documents, persist_directory, similarity_search, as_retriever |
| **[Day25](docs/Day25.md)** | Conv1D · MaxPooling1D 데이터셋 적용 & RAG 체인 · Gradio 챗봇 & FAISS 벡터 DB 저장 · 불러오기 | 2026-10-07 | MaxPooling1D, ChatPromptTemplate, create_stuff_documents_chain, create_retrieval_chain, Gradio ChatInterface, FAISS, save_local, load_local, similarity_score_threshold |
| **[Day26](docs/Day26.md)** | 앙상블 모델 (다중 입력 · 다중 출력) & PDF RAG 챗봇 & HuggingFace 로컬 임베딩 (bge-m3 · Qwen3) | 2026-10-08 | Concatenate, concatenate, Model(inputs=[...], outputs=[...]), PyPDFLoader, HuggingFaceEmbeddings, bge-m3, Qwen3-Embedding-0.6B |
| **[Day27](docs/Day27.md)** | 단일 입력 다중 출력 모델 & 주가 데이터 LSTM · Conv1D 앙상블 (삼성전자 시가 예측 · 가중치 제출) & 대화 기억 RAG 챗봇 | 2026-10-12 | thousands, [::-1], MessagesPlaceholder, HumanMessage, AIMessage, partial, create_history_aware_retriever |
| **[Day28](docs/Day28.md)** | 가중치 확인 · 동결 (trainable) & VGG16 전이학습 (cifar10 · cifar100) & RAG 검색 문서 확인 · score_threshold · 프롬프트 규칙 | 2026-10-13 | model.weights, trainable_weights, trainable, keras.applications, VGG16, weights='imagenet', include_top |
| **[Day29](docs/Day29.md)** | VGG16 전이학습 이미지 데이터셋 적용 & 층별 trainable · 부분 동결 & keras.applications 전이학습 모델 비교 (model_list) | 2026-10-14 | model.layers, layers[i].trainable, set_option, VGG19, ResNet50, DenseNet201, MobileNetV2, InceptionV3, Xception, filterwarnings |
| **[Day30](docs/Day30.md)** | BM25 키워드 검색 & Chroma 벡터 검색 & EnsembleRetriever hybrid 검색 | 2026-10-15 | BM25, BM25Retriever, rank_bm25, EnsembleRetriever, hybrid 검색 |
| **[Day31](docs/Day31.md)** | 미니 프로젝트 시작 | 2026-10-16 | - |
| **[Day32](docs/Day32.md)** | LangGraph 입문 (TypedDict State & add_messages Reducer & StateGraph Node · Edge 챗봇) | 2026-10-19 | TypedDict, Annotated, add_messages, Reducer, StateGraph, add_node, add_edge, START, END, compile |
| **[Day33](docs/Day33.md)** | LangGraph Tool Calling (TavilySearch · DuckDuckGo 웹 검색 & ToolNode · tools_condition 조건부 Edge & 그래프 이미지 저장) | 2026-10-20 | bind_tools, TavilySearch, DuckDuckGoSearchRun, ToolNode, tools_condition, add_conditional_edges, get_graph, draw_mermaid_png |
| **[Day34](docs/Day34.md)** | LangGraph 그래프 이미지 출력 & InMemorySaver 대화 메모리 & 병렬 실행 (Parallel Execution) | 2026-10-21 | BytesIO, Image.open, InMemorySaver, checkpointer, thread_id, Parallel Execution |
| **[Day35](docs/Day35.md)** | LangGraph 병렬 결과 LLM 통합 (merge) & 머신러닝 트리 모델 feature_importances_ & XGBoost F score / Gain score | 2026-10-22 | DecisionTreeClassifier, RandomForestClassifier, GradientBoostingClassifier, XGBClassifier, XGBRegressor, model.score, feature_importances_, get_score, plot_importance |
| **[Day36](docs/Day36.md)** | Hermes Agent 설치 (미니 프로젝트와 별도 수업 진도) | 2026-10-23 | Hermes Agent |
| **[Day37](docs/Day37.md)** | Hermes Agent 텔레그램 연동 (미니 프로젝트와 별도 수업 진도) & 미니 프로젝트 진행 | 2026-10-26 | Hermes Agent, 텔레그램 연동 |
| **[Day38](docs/Day38.md)** | 미니 프로젝트 진행 | 2026-10-27 | - |
| **[Day39](docs/Day39.md)** | 미니 프로젝트 진행 | 2026-10-28 | - |
| **[Day40](docs/Day40.md)** | 미니 프로젝트 발표 | 2026-10-29 | - |
| **[Day41](docs/Day41.md)** | **(퓨리오사 NPU)** Furiosa AI RNGD WSL 설치 & Miniconda 연결 | 2026-10-30 | **(퓨리오사 NPU)** RNGD, WSL, Miniconda |
| **[Day42](docs/Day42.md)** | KFold 교차 검증 & cross_val_score (iris 분류 · california 회귀)<br>/ **(퓨리오사 NPU)** RNGD furiosa-llm 서빙 | 2026-11-02 | KFold, cross_val_score<br>/ **(퓨리오사 NPU)** furiosa-llm serve |
| **[Day43](docs/Day43.md)** | KFold 교차 검증 Kaggle 데이터 적용 & train_test_split + cross_val_predict & all_estimators 전체 모델 비교 (KFold)<br>/ **(퓨리오사 NPU)** furiosa-llm LLM · Tool calling | 2026-11-03 | cross_val_predict, all_estimators, type_filter<br>/ **(퓨리오사 NPU)** LLM, SamplingParams, tools, tool_choice, fxb |
| **[Day44](docs/Day44.md)** | Ollama 설치 & Gemma4 E2B · Qwen3-4B 양자화 실행 | 2026-11-04 | Ollama, Gemma4 E2B, Qwen3-4B, 양자화 |
| **[Day45](docs/Day45.md)** | 파이썬 모듈 · 패키지 import & 데이터셋별 all_estimators 최고 모델 비교 & for 문 하이퍼파라미터 튜닝 · GridSearchCV<br>/ **(퓨리오사 NPU)** furiosa-llm LangChain 연결 · 스트리밍 | 2026-11-05 | import, from ~ import, \_\_name\_\_, StratifiedKFold, GridSearchCV, best_params_, best_score_<br>/ **(퓨리오사 NPU)** llm.stream, stream=True, time.perf_counter |
| **[Day46](docs/Day46.md)** | RandomizedSearchCV 하이퍼파라미터 탐색 & KerasRegressor 신경망 하이퍼파라미터 튜닝 | 2026-11-06 | RandomizedSearchCV, param_distributions, n_iter, KerasRegressor |
| **[Day47](docs/Day47.md)** | HalvingGridSearchCV 단계별 후보 축소 하이퍼파라미터 탐색 & 전체 실습 코드 주석 정리<br>/ **(퓨리오사 NPU)** RNGD 응답 시간 · TTFC · TPS 측정 | 2026-11-09 | HalvingGridSearchCV, min_resources, max_resources, n_candidates · n_resources<br>/ **(퓨리오사 NPU)** usage_metadata, TTFC, prefill · decode, next(iter()) |
| **[Day48](docs/Day48.md)** | 파이썬 map · lambda<br>/ **(퓨리오사 NPU)** RNGD 동시 요청 Continuous Batching 처리량 비교 & KV Cache · Prefix Cache 확인 (/metrics) | 2026-11-10 | map, lambda<br>/ **(퓨리오사 NPU)** ThreadPoolExecutor, max_workers, pool.map, statistics.mean, continuous batching, KV Cache, Prefix Cache, /metrics |
| **[Day49](docs/Day49.md)** | **(퓨리오사 NPU)** RNGD 순차 · 동시 요청 처리량 비교 (RPS · Output TPS) & submit 으로 요청별 완료 순서 확인 & Prefix Cache 적중 측정 & 서버 /metrics 지표 확인 | 2026-11-11 | **(퓨리오사 NPU)** pool.submit, Future.result, time.sleep, RPS, Output TPS, requests.get, raise_for_status, num_requests_running, num_requests_waiting |
| **[Day50](docs/Day50.md)** | 활성화 함수 직접 구현 · 시각화 (sigmoid · tanh · ReLU · SiLU · Mish · ELU · SELU · Leaky ReLU) & R-CNN · Fast R-CNN · Faster R-CNN · Mask R-CNN 논문 발표 | 2026-11-12 | sigmoid, tanh, ReLU, SiLU, Mish, ELU, SELU, Leaky ReLU, np.arange, R-CNN · Fast · Faster · Mask R-CNN |
| **[Day51](docs/Day51.md)** | softmax 직접 구현 · 원그래프 & 경사 하강법(gradient descent) 직접 구현 & learning rate 가중치 갱신 & TensorBoard 콜백<br>/ **(퓨리오사 NPU)** RNGD eager · overlap 스케줄링 처리량 비교 | 2026-11-13 | softmax, plt.pie, np.linspace, 경사 하강법, gradient, TensorBoard, log_dir, histogram_freq, write_graph, write_images<br>/ **(퓨리오사 NPU)** --enable-overlap-scheduling, eager, overlap scheduling |
| **[Day52](docs/Day52.md)** | 결측치 처리 (interpolate 보간 · fillna · ffill · bfill) & sklearn SimpleImputer · KNNImputer · IterativeImputer & pandas loc · iloc 행 · 열 선택 | 2026-11-16 | interpolate, to_datetime, ffill, bfill, SimpleImputer, KNNImputer, IterativeImputer, n_iter_, loc |
| **[Day53](docs/Day53.md)** | pandas 조건 행 선택 (불리언 인덱싱) & IQR 이상치 탐지 (np.percentile · boxplot) & 이상치 처리 (NaN 후 결측치 처리 · np.clip) | 2026-11-17 | 불리언 인덱싱, IQR, np.percentile, 사분위, lower · upper bound, boxplot, axhline, np.clip |
| **[Day54](docs/Day54.md)** | 파이썬 데코레이터 (Decorator) 기본 구조 · @ 문법 & 함수 실행 시간 측정 timer 데코레이터<br>/ **(퓨리오사 NPU)** RNGD LangChain Tool Calling (@tool · bind_tools · tool_calls 도구 실행 · 도구 여러 개 선택) | 2026-11-18 | Decorator, @, wrapper, 함수를 인자로 전달, timer<br>/ **(퓨리오사 NPU)** @tool, tool_calls, tool.invoke, tool_map, --enable-auto-tool-choice, --tool-call-parser |
| **Day55** | Attention Is All You Need (Transformer) 논문 발표 | 2026-11-19 | Attention Is All You Need, Transformer |
| **[Day56](docs/Day56.md)** | BatchNormalization 위치 비교 (없음 · keras 방식 · 2015 논문 방식) & 논리 게이트 AND · OR · XOR & XOR 문제 해결 (다층 퍼셉트론 · DecisionTree) | 2026-11-20 | BatchNormalization 위치, Activation, use_bias, Perceptron, LinearSVC, XOR 문제, 다층 퍼셉트론 |
| **[Day57](docs/Day57.md)** | **(퓨리오사 NPU)** RNGD LangChain Agent (create_agent 메시지 흐름 · 도구 4 개 선택 · recursion_limit 단계 제한 · 도구 오류 try / except · while + input() 계산 Agent 미니 프로젝트) | 2026-11-23 | **(퓨리오사 NPU)** create_agent, system_prompt, messages, ToolMessage, recursion_limit, GraphRecursionError, ZeroDivisionError, while True |
| **[Day58](docs/Day58.md)** | 앙상블 Bagging (BaggingRegressor · bootstrap) & Voting (hard · soft, XGBoost · LightGBM · CatBoost · RandomForest) & Stacking (for 문 직접 구현 · StackingClassifier) | 2026-11-24 | BaggingRegressor, bootstrap, max_samples, VotingClassifier, hard · soft voting, LGBMClassifier, CatBoostClassifier, Stacking, StackingClassifier, final_estimator |
| **[Day59](docs/Day59.md)** | 모델 저장 · 불러오기 (joblib · pickle · XGBoost save_model · load_model) & 상관계수 (df.corr · seaborn heatmap) | 2026-11-25 | joblib.dump · load, pickle.dump · load, save_model, load_model, set_params, early_stopping_rounds, df.corr, sns.heatmap |
| **Day60** | ReAct: Synergizing Reasoning and Acting in Language Models (ReAct) 논문 발표 | 2026-11-26 | ReAct, Reasoning + Acting |
| **Day61** | PoC 기업 연계 프로젝트 미팅 준비 및 미팅 진행 & 논문 공부 | 2026-11-27 | - |
| **[Day62](docs/Day62.md)** | PyTorch 입문 (Miniconda 가상환경 설치 · GPU · CUDA 확인 & tensor device · .cuda() · set_default_device & nn.Linear · MSELoss · SGD 선형 회귀 훈련 루프) | 2026-11-30 | torch.cuda.is_available, .cuda(), set_default_device, nn.Linear, MSELoss, optim.SGD, backward · step |
| **[Day63](docs/Day63.md)** | PyTorch 평가 · 예측 (model.train · model.eval · torch.no_grad, evaluate 함수) & GPU 에서 훈련 · 평가 · 예측 (torch.device · .to(DEVICE)) | 2026-12-01 | model.eval, torch.no_grad, evaluate, torch.device, .to(DEVICE) |
| **[Day64](docs/Day64.md)** | PyTorch Standard Scaling 직접 구현 & torch.no_grad 확인 & nn.Sequential 깊은 모델 & 다중 입력 · 다중 출력 (MLP) & train / test 분리 | 2026-12-02 | Standard Scaling, torch.mean · torch.std (dim=0), nn.Sequential, .cpu().numpy(), train / test 분리 |
| **[Day65](docs/Day65.md)** | PyTorch train_test_split & 이진 분류 (Sigmoid · BCELoss · accuracy_score: cancer · santander) & 회귀 (MSELoss · r2_score: california · diabetes) | 2026-12-03 | train_test_split, nn.Sigmoid, BCELoss, accuracy_score, MSELoss, r2_score |
| **Day66** | You Only Look Once: Unified, Real-Time Object Detection (YOLO) 논문 발표 | 2026-12-04 | YOLO, Real-Time Object Detection |
| **Day67** | 순전파 · 역전파 손계산 (연쇄 법칙으로 기울기를 구해 가중치 갱신) | 2026-12-07 | 순전파, 역전파, 연쇄 법칙 (Chain Rule), 가중치 갱신 |
| **[Day68](docs/Day68.md)** | PyTorch 다중 분류 (CrossEntropyLoss · argmax · accuracy_score: iris) & 랜덤 고정 (random · numpy · torch · cuda seed) | 2026-12-08 | nn.CrossEntropyLoss, torch.long, torch.argmax, torch.manual_seed, 랜덤 고정 |
| **[Day69](docs/Day69.md)** | 파이썬 클래스 상속 (__init__ 생성자 · super().__init__ 실행 순서) & 부모 · 자식 클래스 변수 (super().babo + self.cheonje = 9) & PyTorch class Model (nn.Module · forward · Dropout: iris · california · cancer · wine) | 2026-12-09 | class, 상속, __init__, self, super().__init__, 클래스 변수, super(), nn.Module, forward, nn.Dropout |
| **Day70** | LLMs Get Lost in Multi-Turn Conversation 논문 발표 | 2026-12-10 | LLMs Get Lost in Multi-Turn Conversation, Multi-Turn |
| **Day71** | Kaggle NameThatLLM & AI Factory 2026 LangChain Personal Agent Hackathon 발표 & 최종 프로젝트 진행 | 2026-12-11 | NameThatLLM, LangChain Personal Agent Hackathon, 최종 프로젝트 |
| **[Day72](docs/Day72.md)** | PyTorch TensorDataset · DataLoader batch 훈련 (train · evaluate 함수 loader 반복 · torch.cat: cancer · iris · california · wine) | 2026-12-14 | TensorDataset, DataLoader, batch_size, shuffle, iter · next, torch.cat |
| **[Day73](docs/Day73.md)** | PyTorch torchvision MNIST DNN (.data / 255. · reshape · view · TensorDataset · DataLoader) & acc 를 함께 반환하는 train · evaluate | 2026-12-15 | torchvision, MNIST, reshape, view, nn.Sequential, accuracy |
| **[Day74](docs/Day74.md)** | PyTorch transforms (ToTensor · Lambda · Resize) · Dropout & CNN (Conv2d · MaxPool2d · nn.Flatten): MNIST · FashionMNIST · CIFAR10 · CIFAR100 & torchinfo summary | 2026-12-16 | transforms, Dropout, Conv2d, MaxPool2d, nn.Flatten, torchinfo summary |
| **Day75** | Atlas 논문 발표 & 최종 프로젝트 진행 | 2026-12-17 | Atlas, 최종 프로젝트 |
| **[Day76](docs/Day76.md)** | PyTorch RNN · LSTM 시계열 예측 (nn.RNN · nn.LSTM · batch_first · x[:, -1, :]) & reshape · view · contiguous | 2026-12-18 | nn.RNN, nn.LSTM, batch_first, timesteps, view, contiguous |
| **Day77** | 최종 프로젝트 발표 리허설 | 2026-12-21 | 최종 프로젝트, 발표 리허설 |
| **[Day78](docs/Day78.md)** | PyTorch Custom Dataset (Dataset 상속 · `__init__` · `__len__` · `__getitem__`) & MNIST CustomDataset + CNN | 2026-12-22 | Dataset, `__getitem__`, `__len__`, DataLoader, TensorDataset, CNN |
| **Day79** | 최종 프로젝트 발표 | 2026-12-23 | 최종 프로젝트, 발표 |
| **[Day80](docs/Day80.md)** | PyTorch Netflix 주가 예측 (pandas csv → Custom Dataset timesteps 30 · MinMax → nn.LSTM 회귀) | 2026-12-24 | pd.read_csv, Custom Dataset, timesteps, MinMax, nn.LSTM, 시계열 회귀 |

---

## 📁 디렉토리 구조

```
C:\furiosa_study\
├─── keras1/                                                          (Day01 ~ Day21 Keras 실습)
│   ├── keras01.py ~ keras06_batch.py                                 (Day01)
│   ├── keras07_matrix.py ~ keras09_train_test1.py                    (Day02)
│   ├── keras09_train_test2.py ~ keras12_R2_RMSE_boston.py            (Day03)
│   ├── keras12_R2_RMSE_01_boston.py ~ keras13_ddareung.py            (Day04)
│   ├── keras13_ddareung01.py ~ keras14_kaggle_bike1.py               (Day05)
│   ├── keras15_verbose.py ~ keras20_EarlyStopping1_...py             (Day06)
│   ├── keras20_EarlyStopping2_diabetes.py ~ keras22_...py            (Day07)
│   ├── keras23_softmax1_OneHot_iris.py ~ keras23_softmax4_...py      (Day08)
│   ├── keras24_kaggle_santander_categorical.py ~ keras27_...py       (Day09)
│   ├── keras28_Scaler01_california.py ~ keras28_Scaler10_...py       (Day09~Day10)
│   ├── keras29_1_save_model.py ~ keras29_4_load_model2.py            (Day10)
│   ├── keras29_5_save_weights.py ~ keras34_hamsu10_digits.py         (Day11)
│   ├── keras35_gpu_test00.py ~ keras36_cnn2_mnist_imshow.py          (Day12)
│   ├── keras36_cnn3_mnist1.py ~ keras39_MaxPolling0.py               (Day13)
│   ├── keras39_MaxPooling1_mnist.py ~ keras42_cnn10_digits.py        (Day14)
│   ├── keras43_hamsu01_mnist.py ~ keras45_04_catdog_load_npy.py      (Day15)
│   ├── keras46_01_save_npy_horse.py ~ keras50_flow1.py               (Day16)
│   ├── keras50_flow2_next.py ~ keras51_augment5_...py                (Day17)
│   ├── keras52_optimizer01_california.py ~ keras55_LSTM1_summary.py  (Day18)
│   ├── keras55_LSTM2_scale.py ~ keras56_split2_samcode.py            (Day19)
│   ├── keras56_split3.py ~ keras58_kaggle_jena2.py                   (Day20)
│   └── keras59_Bidirectional1.py ~ keras59_Bidirectional3_jena.py    (Day21)
├─── keras2/                                                          (Day22 ~ Day29 · Day46 · Day50 ~ Day51 · Day56 Keras 실습)
│   ├── keras60_Tokenizer1.py ~ keras61_Embedding04_important.py      (Day22)
│   ├── keras62_1_reuters.py ~ keras65_Reshape2.py                    (Day23)
│   ├── keras66_jena_CNN.py ~ keras67_Conv1D_3_jena.py                (Day24)
│   ├── keras68_Conv1D_02_diabetes.py ~ keras68_Conv1D_14_...py       (Day25)
│   ├── keras69_ensemble1.py ~ keras69_ensemble3.py                   (Day26)
│   ├── keras69_ensemble4.py ~ keras70_samsung4_...py                 (Day27)
│   ├── keras71_trainable_weights1.py ~ keras73_vgg16_02_cifar100.py  (Day28)
│   ├── keras73_vgg16_03_man_horse.py ~ keras76_all_T_06_cat_dog.py   (Day29)
│   ├── keras77_hyperParameter02_diabets.py                           (Day46)
│   ├── keras78_01_sigmoid.py ~ keras78_08_leaky_relu.py              (Day50)
│   ├── keras78_09_softmax.py ~ keras80_Tensorboard.py                (Day51)
│   └── keras81_batchNormalization1.py ~ keras81_..._3.py             (Day56)
├─── RAG/                                                             (LangChain 실습)
│   ├── rag01_key_insert.py ~ rag09_out_parser02.py                   (Day21)
│   ├── rag10_Embedding01.py ~ rag10_Embedding02.py                   (Day22)
│   ├── rag11_Chroma01_save.py ~ rag12_Chroma03_save.py               (Day24)
│   ├── rag12_Chroma04_load.py ~ rag18_FAISS_gradio_...py             (Day25)
│   ├── rag19_PyPDF_1.py ~ rag20_embedding4_ChatBot.py                (Day26)
│   ├── rag21_Gradio_history.py                                       (Day27)
│   ├── rag22_Gradio_1_doc_check.py ~ rag22_Gradio_3_prompt.py        (Day28)
│   └── rag23_01_bm25_search.py ~ rag23_03_hybrid_search.py           (Day30)
├─── LangGraph/                                                       (LangGraph 실습)
│   ├── lg01_TypedDict.py ~ lg04_Node_Edge_Add.py                     (Day32)
│   ├── lg05_ToolNode.py ~ lg07_ToolNode_graph01.py                   (Day33)
│   ├── lg07_ToolNode_graph02.py ~ lg09_Parallel_...py                (Day34)
│   └── lg09_Parallel_Execution_absorption3.py                        (Day35)
├─── ml/                                                              (머신러닝 실습)
│   ├── m01_feature_importances01.py ~ m01_..._04_graph.py            (Day35)
│   ├── m02_kfold_00_iris.py ~ m02_kfold_01_california.py             (Day42)
│   ├── m02_kfold_05_kaggle_bike.py ~ m05_all_estimators2_kfold.py    (Day43)
│   ├── m06_all_estimators1_to_data.py ~ m08_GridSearchCV_02_...py    (Day45)
│   ├── m09_RandomSearchCV_00.py ~ m09_RandomSearchCV_02_diabetes.py  (Day46)
│   ├── m10_HalvingGridSearchCV.py                                    (Day47)
│   ├── m11_1_and.py ~ m14_5_xor_resolved2.py                         (Day56)
│   ├── m15_Bagging01_california.py ~ m18_Stacking03_diabetes.py      (Day58)
│   └── m19_joblib1_save.py ~ m22_correlation3.py                     (Day59)
├─── furiosa01_rngd/                                                  (Furiosa RNGD 실습 1)
│   ├── f01_furiosa_test.py                                           (Day42)
│   ├── f02_tutorial.py ~ f04_fxb_direct_select.py                    (Day43)
│   └── f05_langchain.py ~ f08_pkg02_stream.py, a_kingkeras.py        (Day45)
├─── furiosa02_rngd/                                                  (Furiosa RNGD 실습 2 - 응답 시간 · TTFC · TPS · 동시 요청 · KV Cache · RPS · overlap 스케줄링 · Tool Calling · Agent)
│   ├── f11_basic.py ~ f18_compare.py, kingkeras.py                   (Day47)
│   ├── f21_continuous_batching1.py ~ f22_kv_cache2.py, kingkeras.py  (Day48)
│   ├── f21_..._batching3.py, f23_prefix_cache1.py ~ f29_...py        (Day49)
│   ├── f30_overlap_eager1.py ~ f30_overlap_eager2.py                 (Day51)
│   ├── f31_tool_test.py ~ f34_multi_tools.py, kingkeras.py           (Day54)
│   └── f35_agent1.py ~ f39_agent_project.py                          (Day57)
├─── python/                                                          (파이썬 map · lambda · 데코레이터 · 클래스 실습)
│   ├── p01_map.py ~ p02_lambda3.py                                   (Day48)
│   ├── p03_Decorator.py ~ p04_Deco_timer.py                          (Day54)
│   └── p05_class_init01.py ~ p05_class_init02.py                     (Day69)
├─── python_pkg/                                                      (파이썬 모듈 · 패키지 실습)
│   ├── p01_car.py ~ p51_from_module.py                               (Day45)
│   └── machine/, machine/test/                                       (Day45 패키지 실습 모듈)
├─── pandas/                                                          (pandas 결측치 · 이상치 처리 · loc · iloc 실습)
│   ├── pd01_bogan1_interpolate.py ~ pd06_loc_iloc2_range.py          (Day52)
│   └── pd06_loc_iloc3_conditions.py ~ pd07_outlier2.py               (Day53)
├─── Pytorch/                                                         (PyTorch 실습)
│   ├── test0001.py, torch01_gpu.py ~ torch04_1.py                    (Day62)
│   ├── torch04_1.py, torch04_2_gpu.py                                (Day63)
│   ├── torch05_scale.py ~ torch09_train_test1.py                     (Day64)
│   ├── torch09_train_test2.py ~ torch11_regression_02_diabetes.py    (Day65)
│   ├── torch12_multiple_00_iris.py, torch13_random_fix.py            (Day68)
│   ├── torch14_class00_iris.py ~ torch14_class08_wine.py             (Day69)
│   ├── torch15_DataLoader00_iris.py ~ torch15_DataLoader08_wine.py   (Day72)
│   ├── torch16_1_mnist.py                                            (Day73)
│   ├── torch16_2_mnist_transforms.py ~ torch18_summary.py            (Day74)
│   ├── torch19_RNN1.py ~ torch21_LSTM1.py                            (Day76)
│   ├── torch22_CustomDataset1.py ~ torch23_CustomDataset5_Mnist.py   (Day78)
│   └── torch24_netfilx.py                                            (Day80)
├─── _save/                                                           (저장한 모델 / 가중치 - .gitignore 제외)
│   ├── keras29/ ~ keras34/                                           (model.save / save_weights / ModelCheckpoint 저장 파일)
│   ├── keras44/                                                      (cat_dog MCP 저장 파일)
│   ├── keras45/                                                      (npy 실습 MCP 저장 파일)
│   ├── keras46/                                                      (horse-human / rps MCP 저장 파일)
│   ├── keras47/                                                      (npy 로 훈련한 모델 저장 파일)
│   ├── keras51/                                                      (man_woman 증폭 실습 MCP 저장 파일)
│   ├── keras58/                                                      (Jena Climate 시계열 MCP 저장 파일)
│   ├── keras59/                                                      (Jena Climate Bidirectional MCP 저장 파일)
│   ├── keras62/                                                      (Reuters / IMDB MCP · save_weights 저장 파일)
│   ├── keras64/                                                      (표 데이터 LSTM MCP 저장 파일)
│   ├── keras66/                                                      (Jena Climate Conv2D MCP 저장 파일)
│   ├── keras67/                                                      (Jena Climate Conv1D MCP 저장 파일)
│   ├── keras68/                                                      (표 · 이미지 데이터 Conv1D MCP 저장 파일)
│   ├── keras70/                                                      (삼성전자 시가 앙상블 save_weights 가중치)
│   ├── keras73/                                                      (VGG16 전이학습 이미지 데이터셋 MCP 저장 파일)
│   ├── tensorboard/                                                  (TensorBoard 로그 - keras80 _keras80/ train · validation)
│   └── image/                                                        (LangGraph 그래프 구조 PNG - lg07)
├─── _data/
│   ├── rag_data/                                                     (RAG 실습용 텍스트 - samsung / nvidia / AI for All)
│   ├── Attention Is All You Need.pdf                                 (RAG 실습용 PDF 논문 - rag19 · rag20)
│   ├── samsung/                                                      (삼성전자 · 아모레 · 하이닉스 주가 CSV - keras70)
│   ├── ddareung/                                                     (Dacon 따릉이 데이터)
│   ├── kaggle_bike/                                                  (Kaggle Bike Sharing 데이터)
│   ├── kaggle_santander/                                             (Kaggle Santander 고객 거래 예측 데이터 - .gitignore 제외)
│   ├── torch/                                                        (torchvision MNIST · FashionMNIST · CIFAR10 · CIFAR100 - torch16 ~ torch18 download)
│   ├── netflix/                                                      (Netflix 주가 CSV train · test - torch24)
│   ├── kaggle_jena/                                                  (Kaggle Jena Climate 기상 시계열 데이터 - .gitignore 제외)
│   ├── image/                                                        (brain / cat_dog / horse-human / rps / man_woman 이미지 - .gitignore 제외)
│   └── *_npy/                                                        (이미지를 npy 로 저장한 폴더 - .gitignore 제외)
├─── _db/                                                             (Chroma · FAISS 벡터 DB - .gitignore 제외)
│   ├── Chroma11/                                                     (rag11 저장 DB)
│   ├── Chroma12/                                                     (rag12 저장 DB, rag23_02 문서 추가 · rag23_03 불러오기)
│   ├── Faiss17/                                                      (rag17 저장 FAISS DB)
│   ├── Faiss19/                                                      (rag19 저장 FAISS DB - OpenAI 1536 차원)
│   └── Faiss20/                                                      (rag20 저장 FAISS DB - Qwen3 1024 차원, rag21 · rag22 불러오기)
├─── docs/                                                            (Day별 상세 학습 기록)
│   ├── Day01.md
│   ├── Day02.md
│   └── ... Day80.md
├─── README.md                                                        (전체 목차)
├─── dataset.txt                                                      (실습 데이터셋 번호 · 이름 목록)
├─── .env                                                             (API 키 - .gitignore 제외)
├─── .gitignore
└─── .vscode/
```

---

## 📊 학습 진행도 (완료율)

**기간:** 2026-08-31 ~ 2026-12-24 (토요일, 일요일, 법정 공휴일 제외: 추석 3일, 한글날 1일, 대체공휴일 1일)  
**총 수업일:** 80일 (640시간)  
**완료:** 80일 (Day01 ~ Day80)  
**완료 시간:** 640시간  
**완료율: 100%**

---

**마지막 업데이트:** 2026-12-24  
**최근 학습:** Day80 - PyTorch Netflix 주가 예측 (Custom Dataset + nn.LSTM)
