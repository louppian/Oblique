"""NIH CARZero: existing caches -> two tables, two figures, decompostion.md."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[3]
import sys
sys.path.insert(0,str(ROOT/'code'))
from data.cache import save_arrays
OUT = Path(__file__).resolve().parent
CACHE = ROOT / 'cache/carzero/nih'


def unit(x):
    x = np.asarray(x, dtype=np.float64)
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def analyze(u, noise):
    u, noise = unit(u), unit(noise)
    mu = u.mean(0)
    R = np.linalg.norm(mu)
    r, b = mu / R, unit(noise.mean(0))
    g = r @ b
    c, x = u @ r, u @ b
    y = (c - g*x) / np.sqrt(1-g*g)
    alpha, beta = (c-g*x)/(1-g*g), (x-g*c)/(1-g*g)
    v = u-alpha[:, None]*r-beta[:, None]*b
    length = np.linalg.norm(v, axis=1)
    angle = np.degrees(np.arctan2(y, x))
    mean_v = np.linalg.norm(v.mean(0))
    m = unit(r-b)
    assert np.max(abs(alpha**2+beta**2+2*g*alpha*beta+length**2-1)) < 1e-10
    assert max(np.max(abs(v@r)), np.max(abs(v@b))) < 1e-10
    stats = dict(N=len(u), R=R, noise_R=np.linalg.norm(noise.mean(0)), gamma=g,
                 theta=np.degrees(np.arccos(g)), arc=np.arccos(g),
                 phi=np.degrees(np.arccos(np.clip(r@m, -1, 1))),
                 mean_residual=mean_v, kappa=mean_v/length.mean(),
                 V=1-(mean_v/length.mean())**2,
                 variance=np.mean(length**2)-mean_v**2,
                 correlation=np.corrcoef(angle, length)[0, 1], corr_noise_residual=np.corrcoef(x,length)[0,1], corr_beta_c=np.corrcoef(beta,c)[0,1])
    for name, values in [('alpha', alpha), ('beta', beta), ('c', c), ('noise_cos', x),
                         ('C', R*c), ('h', (1+alpha-beta)/2), ('residual', length), ('angle', angle)]:
        stats[name] = [values.mean(), values.std(ddof=0)]
    return angle, length, np.array([r, b, m]), stats


def references(ax, theta, sub, color):
    ax.axvspan(0, theta, color=color, alpha=.04)
    ax.axvline(0, color='#666', lw=1)
    ax.axvline(theta, color=color, ls='--', lw=1.5)
    for at, label in [(0, rf'$\hat{{\vec b}}_{sub}$'+'\n0.000°'),
                      (theta, rf'$\hat{{\vec r}}_{sub}$'+f'\n{theta:.3f}°')]:
        ax.text(at, 1.025, label, ha='center', transform=ax.get_xaxis_transform(), fontsize=11)


def style(ax):
    ax.grid(axis='y', alpha=.15)
    ax.spines[['top', 'right']].set_visible(False)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.3f'))


def figures(data):
    plt.rcParams['font.family'] = 'Malgun Gothic'
    plt.rcParams['axes.unicode_minus'] = False
    fig, axes = plt.subplots(2, 2, figsize=(14, 9))
    for j, ((angle, length, _, stats), name, sub, color) in enumerate(zip(
            data, ['이미지', '텍스트'], ['I', 'T'], ['#2767c4', '#d97724'])):
        ax = axes[0, j]
        ax.hist(angle, bins=np.arange(-10, 132, 2), density=True, color=color, alpha=.8, edgecolor='white', lw=.3)
        references(ax, stats['theta'], sub, color)
        ax.set_title(f'{name} · {len(angle):,}개', pad=48, fontsize=16)
        ax.set(xlim=(-10, 130), xlabel='평면 방향각 (°)', ylabel='밀도 (1/°)')
        ax.text(.035, .87, f'평균 {angle.mean():.3f}°\n표준편차 {angle.std():.3f}°', transform=ax.transAxes)
        ax = axes[1, j]
        ax.hist(length, bins=np.linspace(0, 1, 51), density=True, color=color, alpha=.8, edgecolor='white', lw=.3)
        ax.axvline(length.mean(), color=color, ls='--')
        ax.set(xlim=(0, 1), xlabel='잔차크기(평면에서 멀어짐)', ylabel='밀도')
        ax.text(.035, .86, f'평균 {length.mean():.3f}\n표준편차 {length.std():.3f}', transform=ax.transAxes)
        ax.xaxis.set_major_formatter(FormatStrFormatter('%.3f'))
        for deg in [30, 45, 60]:
            ax.axvline(np.sin(np.deg2rad(deg)), color='#777', ls=':', lw=.8)
        secondary = ax.secondary_xaxis('top')
        secondary.set_xticks(np.sin(np.deg2rad([30, 45, 60])))
        secondary.set_xticklabels(['0.500\n30°', '0.707\n45°', '0.866\n60°'], fontsize=10)
    for ax in axes.flat:
        style(ax)
    fig.subplots_adjust(left=.075, right=.97, top=.83, bottom=.10, hspace=.52, wspace=.20)
    fig.text(.5, .025, '보조 눈금: 출력과 각자 평면 사이 각도 · 표준편차는 전체 표본 수 기준', ha='center')
    fig.text(.075, .965, 'NIH · CARZero', fontsize=16, weight='bold')
    fig.savefig(OUT/'figure1.png', dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5.7), sharex=True, sharey=True)
    for ax, (angle, length, _, stats), name, sub, color in zip(
            axes, data, ['이미지', '텍스트'], ['I', 'T'], ['#2767c4', '#d97724']):
        ax.scatter(angle, length, s=2 if len(angle)>1000 else 24,
                   alpha=.10 if len(angle)>1000 else .7, c=color, edgecolors='none', rasterized=True)
        references(ax, stats['theta'], sub, color)
        ax.set_title(f'{name} · {len(angle):,}개', pad=48, fontsize=16)
        ax.set(xlim=(-10, 130), ylim=(0, 1), xlabel='평면 방향각 (°)', ylabel='잔차크기(평면에서 멀어짐)')
        ax.text(.035, .08, f'x 표준편차 {angle.std():.3f}°\ny 표준편차 {length.std():.3f}', transform=ax.transAxes)
        ax.tick_params(labelleft=True)
        style(ax)
        for deg in [30, 45, 60]:
            ax.axhline(np.sin(np.deg2rad(deg)), color='#777', ls=':', lw=.8, alpha=.65)
    secondary = axes[1].secondary_yaxis('right')
    secondary.set_yticks(np.sin(np.deg2rad([30, 45, 60])))
    secondary.set_yticklabels(['30°', '45°', '60°'])
    fig.subplots_adjust(left=.07, right=.91, top=.76, bottom=.17, wspace=.20)
    fig.text(.5, .035, '각자의 평면 기준 · 전체 표본 표시 · 보조 눈금: 출력과 평면 사이 각도', ha='center')
    fig.text(.07, .96, 'NIH · CARZero', fontsize=16, weight='bold')
    fig.savefig(OUT/'figure2.png', dpi=170)
    plt.close(fig)


def figure3(data):
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    theta = [np.deg2rad(d[3]['theta']) for d in data]
    # Preserve each measured arc exactly; fit four cross-encoder dot products in 3D.
    first = np.array([[1., 0, 0], [np.cos(theta[0]), np.sin(theta[0]), 0]])
    second = np.array([[1., 0, 0], [np.cos(theta[1]), np.sin(theta[1]), 0]])
    target = data[0][2][[1,0]] @ data[1][2][[1,0]].T
    def error(rot):
        return (first @ (second @ Rotation.from_rotvec(rot).as_matrix().T).T-target).ravel()
    fits = [least_squares(error, start) for start in [[.6,.9,.4], [2.,1.,-1.], [-1.,2.,1.]]]
    fit = min(fits, key=lambda f: np.sum(f.fun**2))
    second = second @ Rotation.from_rotvec(fit.x).as_matrix().T
    fig = plt.figure(figsize=(14,10))
    ax = fig.add_axes([.04,.12,.92,.76], projection='3d', computed_zorder=False)
    for pair, angle, color, sub in zip([first,second],theta,['#1464de','#f07812'],['I','T']):
        b,r = pair
        e = (r-np.cos(angle)*b)/np.sin(angle)
        corners = np.array([a*b+c*e for a,c in [(-1.2,-1.2),(1.2,-1.2),(1.2,1.2),(-1.2,1.2)]])
        ax.add_collection3d(Poly3DCollection([corners],facecolors=color,edgecolors=color,alpha=.16,linewidths=2,zorder=1))
        for t in [-.6,0,.6]:
            line=np.array([-1.2*b+t*e,1.2*b+t*e]);ax.plot(*line.T,color=color,alpha=.2,lw=.7,zorder=2)
        t=np.linspace(0,2*np.pi,300);circle=np.cos(t)[:,None]*b+np.sin(t)[:,None]*e
        ax.plot(*circle.T,color=color,alpha=.65,lw=1.5,zorder=3)
        t=np.linspace(0,angle,100);arc=np.cos(t)[:,None]*b+np.sin(t)[:,None]*e
        ax.plot(*arc.T,color=color,lw=7,zorder=5)
        for v,label in [(b,'b'),(r,'r')]:
            ax.quiver(0,0,0,*v,color=color,linewidth=2,arrow_length_ratio=.07,zorder=5)
            ax.scatter(*v,color=color,s=45,edgecolors='white',zorder=6)
            ax.text(*(1.15*v),rf'$\hat{{\vec {label}}}_{sub}$',color=color,fontsize=24,zorder=7)
    ax.scatter(0,0,0,color='#444',s=20,zorder=6)
    ax.set(xlim=(-1.4,1.4),ylim=(-1.4,1.4),zlim=(-1.4,1.4))
    ax.set_box_aspect((1,1,1));ax.set_axis_off();ax.view_init(elev=32,azim=45)
    fig.text(.07,.94,'NIH - CARZero pretrain',fontsize=25,weight='bold')
    fig.text(.07,.885,'원점을 지나는 두 평면 · 파랑: 이미지 · 주황: 텍스트 · 굵은 곡선: 단위초구 위 호',fontsize=15)
    fig.text(.5,.075,f"이미지 호 {np.degrees(theta[0]):.3f}°   |   텍스트 호 {np.degrees(theta[1]):.3f}°   |   측정 기하의 3차원 근사",ha='center',fontsize=14)
    fig.savefig(OUT/'figure3.png',dpi=170);plt.close(fig)
    return float(np.sqrt(np.mean(fit.fun**2)))




def write(data, out):
    a,b = [d[3] for d in data]
    cross = np.degrees(np.arccos(np.clip(data[0][2][:2]@data[1][2][:2].T,-1,1)))
    lines = [r'''# NIH CARZero 인코더의 평균–노이즈 기하와 3항 분해

## 1. 분석 목적과 조건

NIH 이미지와 텍스트의 인코더 출력을 평균 방향, 노이즈 방향, 두 방향이 만드는 평면 밖 잔차로 분해한다. 평균 방향의 집중과 개별 표본의 변동을 구분하고, 노이즈 방향과 잔차의 관계를 두 인코더에서 비교한다.

| 항목 | 이미지 | 텍스트 |
|---|---|---|
| 인코더 | ViT-B/16 | BioClinicalMPBERT |
| 분석 표본 | NIH 전체 영상 112,120개 | No Finding 포함 15항목 × 10템플릿 × 긍정·부정, 총 300문장 |
| 노이즈 참조 | 1채널 균등노이즈 1,000개 | 기준 문장별 본문 토큰 수를 유지한 무작위 token 300개 |
| 분석 출력 | Fusion 전 768차원 전역 출력의 단위벡터 | Fusion 전 768차원 전역 출력의 단위벡터 |

이미지 노이즈는 1채널 U(0,1)에서 생성하고 모델 입력에 맞춰 세 채널에 동일하게 복제했다. 텍스트 노이즈는 300개 문장 각각의 본문 토큰을 tokenizer의 특수 토큰을 제외한 어휘에서 균등·복원추출했다. 원문의 특수 토큰, attention mask, padding을 유지하여 기준 문장과 노이즈의 토큰 수 분포를 정확히 맞췄다. 무작위 생성의 seed는 0이다.

각 인코더의 전체 표본과 노이즈 참조에서 각각 기준 방향을 추정했다. 결과는 원래 표본 사이의 기하를 기술한다. 입력 노이즈 강도에 따른 변화는 별도의 실험으로 구분한다.

## 2. 정의와 분해

단위 출력 $\vec u$에 대해 데이터 평균과 노이즈 평균을 각각 계산한다.

$$
\hat{\vec\mu}=\frac1N\sum\vec u,\quad \hat R=\|\hat{\vec\mu}\|,\quad
\hat{\vec r}=\hat{\vec\mu}/\hat R,\qquad
\hat{\bar{\vec u}}=\frac1K\sum\vec u,\quad
\hat{\vec b}=\hat{\bar{\vec u}}/\|\hat{\bar{\vec u}}\|.
$$

첫 번째 합은 데이터, 두 번째 합은 노이즈 참조에 대한 합이다. 평균–노이즈 각도와 평균 방향 정렬을 다음과 같이 정의한다.

$$
\hat\gamma=\hat{\vec r}^{\top}\hat{\vec b}=\cos\hat\theta,
\qquad c=\vec u^\top\hat{\vec r},\qquad C=\hat R c.
$$

$C$는 전체 참조 집합과의 평균 코사인인 conformity이다. 각 인코더의 두 기준 방향을 고정하면

$$
\vec u=\alpha\hat{\vec r}+\beta\hat{\vec b}+\vec v,\qquad
\vec v^\top\hat{\vec r}=\vec v^\top\hat{\vec b}=0,
$$

$$
\alpha=\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{1-\hat\gamma^2},\qquad
\beta=\frac{\vec u^\top\hat{\vec b}-\hat\gamma c}{1-\hat\gamma^2}.
$$

따라서 노이즈 방향 코사인과 잔차 크기는

$$
\boxed{\vec u^\top\hat{\vec b}=\hat\gamma c+(1-\hat\gamma^2)\beta},\qquad
\boxed{\|\vec v\|^2=1-c^2-(1-\hat\gamma^2)\beta^2}
$$

로 연결된다.

## 3. 평균–노이즈 각도와 잔차 분포

| 측정량 | 이미지 | 텍스트 |
|---|---:|---:|''']
    for label,key,index in [(r'데이터 집중도 $\hat R$','R',None),(r'노이즈 집중도 $\Vert\hat{\bar{\vec u}}\Vert$','noise_R',None),(r'평균–노이즈 코사인 $\hat\gamma$','gamma',None),(r'평균–노이즈 각도 $\hat\theta$ (°)','theta',None),(r'노이즈 방향 코사인의 평균','noise_cos',0),(r'잔차 크기의 평균 $\hat L(\vec v)$','residual',0),('잔차 크기의 표준편차','residual',1),(r'잔차 분산 $\operatorname{tr}(\hat\Sigma)$','variance',None)]:
        values=[s[key] if index is None else s[key][index] for s in [a,b]]
        lines.append(f'| {label} | {values[0]:.3f} | {values[1]:.3f} |')
    lines += [f"| 전체 중심화 분산 $1-\\hat R^2$ | {1-a['R']**2:.3f} | {1-b['R']**2:.3f} |",f"| 전체 중심화 분산 중 잔차 비율 | {a['variance']/(1-a['R']**2):.3%} | {b['variance']/(1-b['R']**2):.3%} |",r'''
표준편차는 전체 표본 수를 분모로 계산했으며 비율은 반올림 전 값으로 계산했다. 노이즈 집중도는 노이즈 출력끼리 모이는 정도를, 평균–노이즈 각도는 그 집중 방향과 데이터 평균 방향의 상대적 위치를 나타낸다.

평균 방향을 추정한 표본과 잔차를 집계한 표본이 같으므로 $\frac1N\sum\vec v=\vec0$이다. 따라서

$$
1-\hat R^2=
\frac1N\sum[(c-\hat R)^2+(1-\hat\gamma^2)\beta^2]
+\operatorname{tr}(\hat\Sigma).
$$

표의 잔차 비율은 전체 표본 간 변동 중 평균–노이즈 평면 밖에 놓이는 비중이다. 평균 방향의 공통 성분과 개별 표본의 변동 위치를 구분해 읽는다.

### 분포 그림

가로축은 평면에 투영한 방향과 노이즈 방향 사이의 부호 있는 각도이며, 다음 값을 도 단위로 표시한다.

$$
\operatorname{atan2}\!\left(\frac{c-\hat\gamma\vec u^\top\hat{\vec b}}{\sqrt{1-\hat\gamma^2}},\ \vec u^\top\hat{\vec b}\right).
$$

0°는 노이즈 방향, 세로 점선은 평균 방향이다. 산점도의 세로축은 잔차 크기 $\|\vec v\|$이다. 보조 눈금은 출력과 평면 사이 각도이며 평균–노이즈 각도 $\hat\theta$와 구분한다.

![그림 1. 평면 방향각과 잔차 크기 분포](/D:/Oblique/code/analysis/NIH/figure1.png)

![그림 2. 평면 방향각과 잔차 크기의 관계](/D:/Oblique/code/analysis/NIH/figure2.png)

## 4. 노이즈 방향과 잔차의 관계

| Pearson 상관 | 이미지 | 텍스트 |
|---|---:|---:|''']
    for label,key in [('평면 방향각과 잔차 크기','correlation'),(r'노이즈 방향 코사인과 잔차 크기','corr_noise_residual'),(r'$\beta$와 $c$','corr_beta_c')]:
        lines.append(f'| {label} | {a[key]:.3f} | {b[key]:.3f} |')
    for name,s in [('이미지',a),('텍스트',b)]:
        direction='큰' if s['corr_noise_residual']>0 else '작은'
        lines.append(f"\n{name}에서는 노이즈 방향 코사인이 클수록 잔차가 {direction} 경향이 관측된다(Pearson {s['corr_noise_residual']:.3f}).")
    lines += [r'''
이 상관은 §2의 두 항등식에 따라 해석한다. $c^2$ 감소는 잔차 제곱을 늘리고, $\beta^2$ 증가는 잔차 제곱을 줄인다. 노이즈 코사인에는 $c$와 $\beta$가 서로 다른 가중치로 들어간다. 두 축의 각도는 이 가중치를 정하며, 표본에서 두 좌표가 함께 변하는 방식이 상관에 기여한다.

평균 방향을 제거한 출력에는 다음 성분이 남는다.

$$
\vec u-c\hat{\vec r}=\beta(\hat{\vec b}-\hat\gamma\hat{\vec r})+\vec v,\qquad
\|\hat{\vec b}-\hat\gamma\hat{\vec r}\|=\sin\hat\theta.
$$
''',f"현재 $\\sin\\hat\\theta$는 이미지 {np.sin(np.deg2rad(a['theta'])):.3f}, 텍스트 {np.sin(np.deg2rad(b['theta'])):.3f}이다. 평균 방향 제거 후에도 크기 $|\\beta|\\sin\\hat\\theta$인 노이즈 방향 성분이 남는다. 3항 분해는 이 성분과 평면 밖 잔차를 구분한다.",r'''
노이즈 방향점까지의 실제 거리는 $\|\vec u-\hat{\vec b}\|^2=2(1-\vec u^\top\hat{\vec b})$이다. 노이즈 방향점에 수렴할 때는 $\alpha\to0$, $\beta\to1$, $\|\vec v\|\to0$이 함께 성립한다. 평면 방향각과 잔차 크기를 함께 읽어야 실제 노이즈 근접도가 정해진다.

## 5. 두 인코더의 관계와 점수 기여

| 방향 쌍 | 각도 (°) |
|---|---:|''']
    for i,x in enumerate(['r','b']):
        for j,y in enumerate(['r','b']):
            lines.append(rf'| $\hat{{\vec {x}}}_I$, $\hat{{\vec {y}}}_T$ | {cross[i,j]:.3f} |')
    lines += [r'''
![그림 3. 각 인코더의 평균–노이즈 평면과 단위초구 위 호](/D:/Oblique/code/analysis/NIH/figure3.png)

그림 3은 각 인코더의 평균–노이즈 각도를 보존하고, 인코더 간 네 내적의 오차를 최소화하여 두 평면을 한 3차원 좌표계에 배치한 근사이다. 인코더 간 각도의 측정값은 위 표의 768차원 내적으로 읽는다.

각 잔차는 자기 인코더의 평면에 수직이다. 이미지–텍스트 내적에는 평면 성분끼리의 내적, 평면 성분과 상대 인코더 잔차 사이의 두 교차항, 잔차끼리의 내적이 함께 들어간다.

두 텍스트 후보의 차이를 $\Delta\vec u_T$로 쓰면 후보 점수 차이는

$$
\vec u_I^\top\Delta\vec u_T
=\alpha_I\hat{\vec r}_I^\top\Delta\vec u_T
+\beta_I\hat{\vec b}_I^\top\Delta\vec u_T
+\vec v_I^\top\Delta\vec u_T.
$$

노이즈 방향 성분의 후보 구분 기여는 두 번째 항이다. 후보 차이가 이미지 평면에 수직이면 앞의 두 항은 0이며 잔차의 투영이 점수 차이를 결정한다. 따라서 잔차 크기와 후보 차이에 대한 잔차 방향을 함께 보아야 검색 및 uncertainty와 연결된다. CARZero 최종 판단과의 연결은 cross-attention 이후 실제 점수를 기준으로 평가한다.

## 6. 선행연구와의 연결

[Mind the Gap]의 출력 집중과 모달리티 간 간격 관점에, 현재 분석은 별도로 추정한 노이즈 방향의 위치를 더한다. [Double-Ellipsoid]의 평균 코사인 conformity는 $C=\hat R c$에 연결되며, 현재 분해는 평균 방향 정렬에 함께 섞이는 노이즈 방향 성분과 잔차를 구분한다.

[A4D]는 공격에 따른 임베딩 이동과 텍스트별 코사인 반응을 이용한다(§3.2–3.4, Fig. 4). 현재 분해는 그 점수 변화를 평균 방향·노이즈 방향·잔차의 투영으로 나누어 기술하는 근거를 제공한다. [Whitened CLIP]의 손상 분석은 whitening 이후 크기를 사용한다(§4.2, Fig. 3). 현재의 평면 밖 잔차와 비교할 때 각각의 크기를 정의한 공간을 구분한다.

[Mind the Gap]: </D:/Oblique/reference/Theory/Mind the Gap Understanding the Modality Gap in Multi-modal Contrastive Representation Learning.pdf>
[Double-Ellipsoid]: </D:/Oblique/reference/Theory/The Double-Ellipsoid Geometry of CLIP.pdf>
[A4D]: </D:/Oblique/reference/Application/A Classifier-Agnostic Zero-Shot Adversarial Attack Dection via CLIP.pdf>
[Whitened CLIP]: </D:/Oblique/reference/Application/Whitened CLIP as a Likelihood Surrogate of Images and Captions.pdf>
''']
    (out/'decompostion.md').write_text('\n'.join(lines),encoding='utf-8')


def generate(texts, reference):
    import os, sys, torch
    os.environ['HF_HUB_OFFLINE']='1'
    os.environ['TRANSFORMERS_OFFLINE']='1'
    sys.path.insert(0,str(ROOT/'code/utils'))
    from encoders import Config, load_carzero_model
    torch.set_num_threads(8)
    torch.manual_seed(0)
    model = load_carzero_model(Config(), 'cuda').requires_grad_(False)
    tok = model.process_text(list(texts), 'cuda')
    def encode(ids):
        return torch.cat([model.text_encoder_forward(ids[j:j+64], tok['attention_mask'][j:j+64], tok['token_type_ids'][j:j+64])[1] for j in range(0,len(ids),64)])
    original = torch.nn.functional.normalize(encode(tok['caption_ids']), dim=-1).cpu().numpy()
    error = float(np.max(abs(original-reference)))
    print(f'Original text embedding max error: {error:.8g}', flush=True)
    np.testing.assert_allclose(original, reference, atol=2e-5, rtol=2e-4)
    ids = tok['caption_ids'].cpu().numpy()
    mask = tok['attention_mask'].cpu().numpy()
    body = (mask>0)&~np.isin(ids, model.tokenizer.all_special_ids)
    allowed = np.setdiff1d(np.arange(len(model.tokenizer)), model.tokenizer.all_special_ids)
    from data.token_cache import uniform_tokens
    random,_ = uniform_tokens(ids,model.tokenizer.all_special_ids,allowed,attention_mask=mask)
    assert np.array_equal(random[~body], ids[~body])
    assert not np.isin(random[body],model.tokenizer.all_special_ids).any()
    raw = encode(torch.as_tensor(random,device='cuda')).cpu().numpy()
    unit = raw/np.linalg.norm(raw,axis=1,keepdims=True)
    metadata = dict(method='random_token', seed=0, count=len(texts), length_matching='one_per_reference_text', original_embedding_max_error=error)
    save_arrays(ROOT/'cache/carzero/nih/random_token_noise.npz',unit=unit,raw=raw,tokens=random,original_tokens=ids,attention_mask=mask,lengths=body.sum(1),metadata=json.dumps(metadata),compressed=True)
    print(f'Random token noise: {len(texts)} samples; body lengths {body.sum(1).min()}..{body.sum(1).max()}, mean {body.sum(1).mean():.3f}',flush=True)
    del model
    return unit, metadata


def main():
    threadpool_limits(8)
    with np.load(CACHE/'noise.npz') as noise, np.load(CACHE/'text.npz') as text:
        metadata = json.loads(str(noise['metadata']))
        assert metadata['settings']['noise_family'] == 'uniform_gray'
        assert text['unit'].shape == (300, 768)
        assert all(((text['disease']==d)&(text['polarity']==s)).sum()==10 for d in range(15) for s in ['pos','neg'])
        with np.load(CACHE/'all_image.npz') as image:
            assert json.loads(str(image['metadata']))['checkpoint'] == metadata['settings']['checkpoint']
            if not (CACHE/'random_token_noise.npz').exists():
                generate(text['texts'],text['unit'])
            with np.load(CACHE/'random_token_noise.npz') as random:
                protocol=json.loads(str(random['metadata']))
                assert protocol['method']=='random_token' and len(random['unit'])==len(text['unit'])
                data = [analyze(image['unit'], noise['image_unit']), analyze(text['unit'], random['unit'])]
    figures(data)
    figure3(data)
    write(data,OUT)
    print(f'Saved {OUT}: figure1.png, figure2.png, figure3.png, decompostion.md')


if __name__ == '__main__':
    main()


