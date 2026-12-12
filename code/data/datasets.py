"""Dataset access used by the fixed-encoder analysis context."""
from . import coco, nih


class Datasets:
    def __init__(self,cfg):
        self.cfg=cfg;self._nih=None
        images,captions=coco.records()
        self.coco_images={int(r['id']):r for _,r in images}
        self.coco_dir=cfg.root/'data/coco/val2017'
        self.coco_caption_by_ann={int(r['id']):r['caption'].strip() for r in captions}
        self.coco_first_caption={}
        for row in captions:self.coco_first_caption.setdefault(int(row['image_id']),row['caption'].strip())

    def coco_path(self,image_id):
        return self.coco_dir/self.coco_images[int(image_id)]['file_name']

    @property
    def nih(self):
        if self._nih is None:
            names=nih.cache_ids(self.cfg.nih_root);lookup=nih.paths(self.cfg.nih_root)
            rows=nih.metadata(self.cfg.nih_root).loc[names]
            self._nih=dict(names=names,paths=[lookup[n] for n in names],labels=nih.labels(names,False,self.cfg.nih_root).astype('int64'),findings=rows['Finding Labels'].tolist())
        return self._nih
