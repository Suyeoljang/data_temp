# 배정 모델 (10월 한 달) 재현 순서
데이터: /mnt/project-files/ls/setup_data.sh 로 /tmp/repo 에 받은 뒤, 작업 폴더 /tmp/lsw 기준 (common.py 의 W 경로).
1. load: data_temp/LS CSV → parquet (lot, eq, ret, rsv, avail, route) — train 전 노트의 load 단계 (prep.py 첫 부분 참고, CSV는 utf-8-sig)
2. prep.py   : Lot 대기 구간(3500 WAIT), Photo START/END, 결정(STEPPER JOB 예약), Reticle 위치 이벤트
3. cands.py  : 결정별 S0 후보 (대기 + HOLD 아님 + AVAIL_EQ_LIST 등록 장비), 결정 1초 전 상태
4. flags.py  : 필터 플래그 (다른 Track 사용 중 Reticle, 다른 장비 예약, Reticle 6h 내 다른 노광기/랙, RTD 타장비)
5. funnel.py : 단계별 후보 수·정답 포함률
6. features.py → gfeat.py → add_rsv.py : S5 후보 피처 (f_ 기존, n_ 신규, g_ Reticle 묶음)
7. train.py  : 규칙 기준선 + 기존 피처(3일/18일) + 신규 피처
8. exp.py B|C|D|L, expE.py B : 개선안, 민감도, 상황별 분석
메모리 15GB 기준으로 실험마다 따로 실행합니다.
