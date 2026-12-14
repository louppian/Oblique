"""NIH / COCO: outline notation, reference geometry and residual relations."""
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits

ROOT=Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0,str(ROOT/'code'))
from utils import analysis_report as ar
OUT=Path(__file__).resolve().parent

def unit(x):
    x=np.asarray(x,dtype=np.float64)
    return x/np.linalg.norm(x,axis=-1,keepdims=True)

def measure(u,noise):
    u,noise=unit(u),unit(noise)
    mu=u.mean(0);R=np.linalg.norm(mu);r=mu/R
    noise_mean=noise.mean(0);noise_R=np.linalg.norm(noise_mean);b=noise_mean/noise_R
    gamma=float(r@b);assert 1-gamma*gamma>1e-10
    c=u@r;n=u@b;beta=(n-gamma*c)/(1-gamma*gamma);alpha=c-gamma*beta
    v2=1-c*c-(1-gamma*gamma)*beta*beta
    assert v2.min()>-1e-10
    length=np.sqrt(np.maximum(v2,0))
    plane_var=np.mean((c-R)**2+(1-gamma*gamma)*beta**2)
    assert abs(v2.mean()+plane_var-(1-R*R))<1e-10
    assert abs(c.mean()-R)<1e-10 and abs(n.mean()-R*gamma)<1e-10
    corr=lambda x,y:float(np.corrcoef(x,y)[0,1])
    return dict(N=len(u),K=len(noise),R=R,noise_R=noise_R,gamma=gamma,
                theta=np.degrees(np.arccos(gamma)),phi=np.degrees(np.arccos(np.sqrt((1-gamma)/2))),
                mean_noise=R*gamma,total_var=1-R*R,residual_square=v2.mean(),L=length.mean(),
                beta_c=corr(beta,c),noise_residual=corr(n,length))

def main():
    with threadpool_limits(8):
        data=[]
        for dataset,folder,image_file in [('NIH','carzero/nih','all_image.npz'),('COCO','clip/coco','image.npz')]:
            cache=ROOT/'cache'/folder
            with np.load(cache/'noise.npz') as noise:
                for modality,file in [('image',image_file),('text','text.npz')]:
                    with np.load(cache/file) as z:u=z['unit']
                    if dataset=='COCO' and modality=='text':
                        with np.load(cache/'random_token_noise.npz') as z:n=z['unit']
                        assert len(n)==len(u)
                    else:n=noise[modality+'_unit']
                    data.append(measure(u,n))
    lines=['# NIH·COCO 추정량과 노이즈–잔차 관계','',
           '각 인코더의 전체 참조 표본으로 평균 방향과 노이즈 방향을 추정한다. 아래 표는 같은 참조 표본의 기술 통계다.','',
           '- NIH: CARZero, 이미지 `cache/carzero/nih/all_image.npz`, 텍스트 `text.npz`, 노이즈 `noise.npz`. 이미지 노이즈는 grayscale Gaussian, 텍스트 노이즈는 기존 문자·단어 기준이다.',
           '- COCO: CLIP, 이미지 `cache/clip/coco/image.npz`, 텍스트 `text.npz`. 이미지 노이즈는 `noise.npz`의 RGB 균등분포, 텍스트 노이즈는 `random_token_noise.npz`의 캡션 길이에 맞춘 Random token이다.',
           '- COCO는 저장된 분석 그림과 같은 이미지 5,000개·캡션 25,014개 기준이다. outline의 기존 텍스트 노이즈 1,000개 표와는 노이즈 참조가 다르다.','',
           r'$$\hat{\vec\mu}=\frac1N\sum\vec u,\quad\hat R=\|\hat{\vec\mu}\|,\quad\hat{\vec r}=\hat{\vec\mu}/\hat R,\quad\hat{\vec b}=\hat{\bar{\vec u}}/\|\hat{\bar{\vec u}}\|.$$','',
           r'$$\hat\gamma=\cos\hat\theta=\hat{\vec r}^{\top}\hat{\vec b},\qquad\hat\phi=\arccos\sqrt{(1-\hat\gamma)/2}.$$','']
    sections=[('추정량',[(r'데이터 표본 수 $N$','N'),(r'노이즈 표본 수 $K$','K'),(r'데이터 집중도 $\hat R$','R'),(r'노이즈 집중도 $\|\hat{\bar{\vec u}}\|$','noise_R'),(r'평균–노이즈 각도 $\hat\theta$ (°)','theta'),(r'평균–노이즈 코사인 $\hat\gamma$','gamma'),(r'두 축의 각도 $\hat\phi$ (°)','phi')]),
              ('평균 위치',[(r'$\frac1N\sum\vec u^\top\hat{\vec b}=\hat R\hat\gamma$','mean_noise')]),
              ('집중도와 잔차 크기',[(r'$1-\hat R^2$','total_var'),(r'$\frac1N\sum\|\vec v\|^2$','residual_square'),(r'$\hat L(\vec v)$','L')]),
              ('관측된 상관',[(r'$\beta$와 $c$','beta_c'),(r'$\vec u^\top\hat{\vec b}$와 $\|\vec v\|$','noise_residual')])]
    for title,fields in sections:
        lines+=['## '+title,'','| 측정량 | NIH 이미지 | NIH 텍스트 | COCO 이미지 | COCO 텍스트 |','|---|---:|---:|---:|---:|']
        for label,key in fields:
            lines.append('| '+label.replace('|',r'\vert ')+' | '+' | '.join(str(d[key]) if key in ('N','K') else f'{d[key]:.3f}' for d in data)+' |')
        lines+=['']
    lines += ['## 수식의 연결','',
        r'$$\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad c=\alpha+\hat\gamma\beta.$$','',
        r'$$\vec u^\top\hat{\vec b}=\hat\gamma c+(1-\hat\gamma^2)\beta,\qquad\|\vec v\|^2=1-c^2-(1-\hat\gamma^2)\beta^2.$$','',
        r'$$\frac1N\sum\|\vec v\|^2=1-\hat R^2-\frac1N\sum[(c-\hat R)^2+(1-\hat\gamma^2)\beta^2].$$','',
        '집중도는 평균 밖에 남는 변동의 크기를, 평균–노이즈 각도는 두 방향의 정렬이 섞이는 정도를 설명한다. 실제 상관의 부호는 이 기준에 대한 표본 배치와 함께 해석한다.',
        'NIH 이미지는 β와 c의 음의 상관, 나머지 세 조건은 양의 상관을 보인다. 노이즈 방향 코사인과 잔차 크기의 상관은 NIH 이미지에서 양수, 나머지 세 조건에서 음수다. 이 표는 입력 노이즈 강도를 단계적으로 바꾼 결과와 구분되는 고정 표본의 기하 통계다.','',
        '## 실행','', '`C:/Users/USER/anaconda3/envs/torch_env/python.exe code/analysis/1_alignment/alignment.py`','']
    ar.write(OUT, 'alignement', '\n'.join(lines))
    print(ar.REPORT)

if __name__=='__main__':main()
