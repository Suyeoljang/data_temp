from DB_Connect import CONNECTOR
import pandas as pd
import oracledb
import logging
from pathlib import Path
from datetime import datetime
import sys

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('csv_export.log'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)


def export_to_csv(connection, query, output_filename, chunk_size=10000):
    """
    Oracle 쿼리 결과를 CSV 파일로 내보내는 함수
    대용량 데이터를 처리하기 위해 청크 단위로 읽기
    
    Args:
        connection: Oracle 데이터베이스 연결 객체
        query: 실행할 SQL 쿼리
        output_filename: 저장할 CSV 파일명
        chunk_size: 한 번에 처리할 행 수
    """
    try:
        logger.info(f"쿼리 실행 시작...")
        logger.info(f"쿼리: {query}")
        

        chunk_iter = pd.read_sql(query, connection, chunksize=chunk_size)
        
        first_chunk = True
        total_rows = 0
        
        # 청크 단위로 데이터를 처리하여 CSV 파일에 저장
        for chunk_num, chunk in enumerate(chunk_iter, 1):
            logger.info(f"청크 {chunk_num} 처리 중... (행 수: {len(chunk)})")
            
            # 첫 번째 청크는 헤더와 함께 저장하고, 이후 청크는 헤더 없이 추가
            if first_chunk:
                chunk.to_csv(output_filename, index=False, encoding='utf-8-sig')
                first_chunk = False
            else:
                chunk.to_csv(output_filename, mode='a', header=False, index=False, encoding='utf-8-sig')
            
            total_rows += len(chunk)
            logger.info(f"   누적 처리된 행 수: {total_rows:,}")
        
        logger.info(f"CSV 내보내기 완료!")
        logger.info(f"파일: {output_filename}")
        logger.info(f"총 행 수: {total_rows:,}")
        
        return True
        
    except Exception as e:
        logger.error(f"CSV 내보내기 중 오류 발생: {e}")
        return False

def main():
    """
    메인 실행 함수
    """

    # 추출할 쿼리 정의
    QUERY = """
WITH photo_oper AS (
    SELECT DISTINCT O.OPER
    FROM MWIPOPRDEF O
    WHERE O.FACTORY = 'AFB1'
      AND O.RES_MAIN_GROUP IN (
          SELECT DISTINCT R.RES_MAIN_GROUP
          FROM MRASRESDEF R
          WHERE R.FACTORY = 'AFB1'
            AND R.AREA_ID = 'MODULE#2'
      )
),
-- 이력에 실제로 나온 키만 먼저 뽑아서 고정
base_key AS (
    SELECT /*+ MATERIALIZE */ DISTINCT A.MAT_ID, A.FLOW, A.OPER
    FROM MWIPLOTHIS A
    WHERE A.FACTORY = 'AFB1'
      AND A.TRAN_TIME >= '20261001000000'
      AND A.TRAN_TIME <  '20261007000000'
      AND NVL(TRIM(A.HIST_DEL_FLAG), 'N') <> 'Y'
      AND (   A.OPER     IN (SELECT OPER FROM photo_oper)
           OR A.OLD_OPER IN (SELECT OPER FROM photo_oper))
),
-- 1. 제품별 전체 FLOW 수 (이력에 나온 제품만)
mfc AS (
    SELECT F.MAT_ID, COUNT(F.SEQ_NUM) AS MAT_FLOW_CNT
    FROM MWIPMATFLW F
    WHERE F.FACTORY = 'AFB1'
      AND F.MAT_ID IN (SELECT MAT_ID FROM base_key)
    GROUP BY F.MAT_ID
),
-- 2. 제품 내 현재 FLOW 순번
mfs AS (
    SELECT F.MAT_ID, F.FLOW, MIN(F.SEQ_NUM) AS MAT_FLOW_SEQ
    FROM MWIPMATFLW F
    WHERE F.FACTORY = 'AFB1'
      AND (F.MAT_ID, F.FLOW) IN (SELECT MAT_ID, FLOW FROM base_key)
    GROUP BY F.MAT_ID, F.FLOW
),
-- 3. FLOW별 전체 OPER 수 (이력에 나온 FLOW만)
foc AS (
    SELECT P.FLOW, COUNT(P.SEQ_NUM) AS FLOW_OPER_CNT
    FROM MWIPFLWOPR P
    WHERE P.FACTORY = 'AFB1'
      AND P.FLOW IN (SELECT FLOW FROM base_key)
    GROUP BY P.FLOW
),
-- 4. FLOW 내 현재 OPER 순번
fos AS (
    SELECT P.FLOW, P.OPER, MIN(P.SEQ_NUM) AS FLOW_OPER_SEQ
    FROM MWIPFLWOPR P
    WHERE P.FACTORY = 'AFB1'
      AND (P.FLOW, P.OPER) IN (SELECT FLOW, OPER FROM base_key)
    GROUP BY P.FLOW, P.OPER
),
-- 5. 진행 가능 장비 (이력에 나온 제품·FLOW·OPER만)
aeq AS (
    SELECT PROD, RTE, OPER,
           LISTAGG(EQ_ID, ', ') WITHIN GROUP (ORDER BY EQ_ID) AS AVAIL_EQ_LIST,
           COUNT(*)                                          AS AVAIL_EQ_CNT
    FROM (
        SELECT DISTINCT D.PROD, D.RTE, D.OPER, D.EQ_ID
        FROM ui_eq_dspg_prio_dedi D
        WHERE (D.PROD, D.RTE, D.OPER) IN (SELECT MAT_ID, FLOW, OPER FROM base_key)
    )
    GROUP BY PROD, RTE, OPER
)
SELECT K.MAT_ID, K.FLOW, K.OPER,
       mfc.MAT_FLOW_CNT,
       mfs.MAT_FLOW_SEQ,
       foc.FLOW_OPER_CNT,
       fos.FLOW_OPER_SEQ,
       aeq.AVAIL_EQ_LIST,
       aeq.AVAIL_EQ_CNT
FROM base_key K
LEFT JOIN mfc ON mfc.MAT_ID = K.MAT_ID
LEFT JOIN mfs ON mfs.MAT_ID = K.MAT_ID AND mfs.FLOW = K.FLOW
LEFT JOIN foc ON foc.FLOW   = K.FLOW
LEFT JOIN fos ON fos.FLOW   = K.FLOW   AND fos.OPER = K.OPER
LEFT JOIN aeq ON aeq.PROD   = K.MAT_ID AND aeq.RTE  = K.FLOW AND aeq.OPER = K.OPER

    """


    ##AND PROC_TRANS_DATE >= '20250714000000'
    
    # 출력 파일명 설정 
    output_filename = f'ls_lot_history_oper_261001_261031.csv'
    
    logger.info("CSV 추출 시작")
    logger.info(f"대상 테이블: MWIPLOTHIS")
    logger.info(f"출력 파일: {output_filename}")
    
    try:
        # 데이터베이스 연결
        connection = CONNECTOR('mesmgr', 'mesmgr', "10.147.1.112", 1521, "mesdb")
        if not connection:
            logger.error("데이터베이스 연결 실패.")
            return
        
        # 데이터 건수 확인
        count_query = """
        SELECT COUNT(*) as total_count 
        FROM MWIPLOTHIS 
        WHERE TRAN_TIME >= '20261001000000'
        AND TRAN_TIME < '20261007000000'
        AND FACTORY = 'AFB1'
        """
        
        try:
            count_df = pd.read_sql(count_query, connection)
            total_count = count_df.iloc[0]['TOTAL_COUNT']
            logger.info(f"추출 대상 데이터 건수: {total_count:,} 건")
            
            if total_count == 0:
                logger.warning("조건에 맞는 데이터가 없음.")
                return
                
        except Exception as e:
            logger.warning(f"데이터 건수 확인 중 오류: {e}")
            logger.info("건수 확인 없이 추출 진행.")
        
        # CSV 추출 실행
        success = export_to_csv(connection, QUERY, output_filename)
        
        if success:
            logger.info("모든 작업 성공적으로 완료!")
            
            # 파일 크기 확인
            file_path = Path(output_filename)
            if file_path.exists():
                file_size_mb = file_path.stat().st_size / (1024 * 1024)
                logger.info(f"생성된 파일 크기: {file_size_mb:.2f} MB")
        else:
            logger.error("CSV 추출 실패.")
    
    except Exception as e:
        logger.error(f"프로그램 실행 중 오류 발생: {e}")
    
    finally:
        # 데이터베이스 연결 종료
        if 'connection' in locals() and connection:
            try:
                connection.close()
                logger.info("데이터베이스 연결이 정상적으로 종료!")
            except Exception as e:
                logger.error(f"데이터베이스 연결 종료 중 오류: {e}")

if __name__ == "__main__":
    main()