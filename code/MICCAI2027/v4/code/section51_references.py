"""Results 5.1 — Reference concentration and directional separation."""
from dataset import TRAIN,DISPLAY
from geometry import REFS,angle,norm,unit,np,EmbeddingCache,MODELS
from section_common import save,pd

def run():
    dataset=TRAIN
    refs,angles=[],[]
    for model in MODELS:
        cache=EmbeddingCache(model)
        x=unit(cache.image(TRAIN).astype(float))
        reference=cache
        means=np.array([unit(reference.image_only_noise(k).astype(float)).mean(0) for k in REFS])
        mu=x.mean(0)
        b=unit(means)
        clean_angle=angle(x@unit(mu))
        original=dict(model=model,reference=DISPLAY[dataset],R=norm(mu),mean_deg=clean_angle.mean(),p95_deg=np.percentile(clean_angle,95))
        for key,v,m in zip(REFS,b,means):
            theta=angle(unit(reference.image_only_noise(key).astype(float))@v)
            refs.append(dict(model=model,reference=key,R=norm(m),mean_deg=theta.mean(),p95_deg=np.percentile(theta,95)))
        refs.append(original)
        angles.append(pd.DataFrame(angle(b@b.T),columns=REFS).assign(model=model,reference=REFS))
    save(TRAIN,'concentration',refs)
    save(TRAIN,'angles',pd.concat(angles))

if __name__=='__main__':run()
