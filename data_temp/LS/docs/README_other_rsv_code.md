# 기타 예약 입력 판단 모델 재현 순서
전제: `ls/setup_data.sh`로 데이터를 받고, `ls/assign_month/code/`를 /tmp/lsw/code 에 복사해 load.py → prep.py 실행 (배정 모델 연결까지 하려면 cands → flags → features → gfeat → add_rsv 까지).
이 폴더의 o_*.py 도 /tmp/lsw/code 에 복사합니다. 결과는 /tmp/lsw/o/ 에 생깁니다.
1. o_events.py, o_explore1~3.py : 기타 예약 패턴 분석 (사유·플래그·입력 시점·세션·대상 장비)
2. o_common.py, o_feat.py : 방문 테이블, 시점별 상태 조회, 피처 함수 (질의 시각 1초 전까지만)
3. o_build_eq.py → o_train_eq.py : 대상 장비 순위 데이터·모델
4. o_build_hz.py → o_train_hz.py : 도착 전 예약 + 도착 후 10분 구간 발생 위험 데이터·모델
5. o_reason.py : 사유 예측
6. o_clean.py : 실제 기타예약 정보 없는 생성용 모델(학습 기간 날짜 2겹 교차 예측) + 체크포인트별 장비 확률
7. o_join.py → o_assign_train.py V1|V0|V2|V3 : 배정 모델에 생성 피처 연결 비교
pip: pyarrow, lightgbm, scikit-learn
