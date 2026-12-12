from pathlib import Path
import sys,json
import numpy as np
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parents[3];OUT=Path(__file__).parent;CACHE=ROOT/'cache/chexzero/nih_test'
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.embedding_cache import save_array,collect
sys.path.insert(0,str(ROOT/'code/utils'));import three_term_decomposition as shared
from models import chexzero
from data.token_cache import nih_paths,uniform_tokens

def main():
    threadpool_limits(8);a=np.load(CACHE/'embeddings.npz');t=np.load(CACHE/'templates300.npz')
    if not (CACHE/'random_token_noise300.npy').exists():
        import torch
        import torch.nn.functional as F
        torch.set_num_threads(8);model=chexzero.load().requires_grad_(False)
        tokens=chexzero.tokenize(t['prompts']).numpy()
        random,lengths=uniform_tokens(tokens,[0,49406,49407],np.arange(1,49406))
        with torch.inference_mode():noise=torch.cat([F.normalize(model.encode_text(torch.from_numpy(batch).cuda()).float(),dim=-1) for batch in np.array_split(random,3)]).cpu().numpy()
        save_array(nih_paths()[0],random);save_array(nih_paths()[1],lengths);save_array(CACHE/'random_token_noise300.npy',noise)
    data=[shared.analyze(a['images'],a['noise']),shared.analyze(t['texts'],np.load(CACHE/'random_token_noise300.npy'))]
    shared.OUT=OUT;shared.TITLE='NIH · CheXzero ViT-B/32 · 인코더 고정'
    metadata={'description':['- 공식 CheXzero 단일 체크포인트: best_64_0.0001_original_35000_0.864.pt. ViT-B/32, 224px, 512차원.','- NIH 공식 test 이미지 25,596장, 기존 15항목 × 긍정·부정 × 10템플릿 = 300문장.','- 이미지 노이즈: 224px 1ch 균등노이즈 1,000개, SeedSequence([0,1101]); 모델 입력 채널에 동일 값 복제.','- 텍스트 노이즈: 300문장 각각의 본문 토큰 수를 유지한 무작위 토큰, seed 0. 특수 토큰과 패딩 유지.','- 이미지·텍스트 인코더 고정. 각 모달리티의 전체 데이터 평균 및 노이즈 평균 방향을 한 번 계산해 고정.','- 기존 code/utils/three_term_decomposition.py의 분석·표·그림 함수를 그대로 사용.','- 이미지 임베딩과 이미지 노이즈는 앞선 A/E 분석과 동일.'], 'figure3_cosine_rmse':0}
    shared.figures(data);metadata['figure3_cosine_rmse']=shared.figure3(data);shared.report(data,metadata)
    (OUT/'decomposition_metadata.json').write_text(json.dumps(dict(metadata,statistics={name:d[3] for name,d in zip(['image','text'],data)}),ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({name:{k:d[3][k] for k in ['N','R','noise_R','theta','residual','h']} for name,d in zip(['image','text'],data)},ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':main()
